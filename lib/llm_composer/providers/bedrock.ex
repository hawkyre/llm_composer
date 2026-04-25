if Code.ensure_loaded?(ExAws) do
  defmodule LlmComposer.Providers.Bedrock do
    @moduledoc """
    Provider implementation for Amazon Bedrock.

    Handles chat completion requests through Amazon Bedrock Converse API. Any
    Bedrock compatible model can be used. To specify any model-specific options for
    the request, you can pass them in the `request_params` option and they will
    be merged into the base request that is prepared.
    """
    @behaviour LlmComposer.Provider

    alias ExAws.Bedrock.EventStream
    alias LlmComposer.Message
    alias LlmComposer.ProviderResponse
    alias LlmComposer.Providers.Utils

    @impl LlmComposer.Provider
    def name, do: :bedrock

    @impl LlmComposer.Provider
    @doc """
    Reference: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
    """
    def run(messages, system_message, opts) do
      model = Keyword.get(opts, :model)

      if model do
        request = build_request(messages, system_message, opts)

        if Keyword.get(opts, :stream_response) do
          request
          |> send_stream_request(model)
          |> wrap_response(opts)
        else
          request
          |> send_request(model)
          |> handle_response()
          |> wrap_response(opts)
        end
      else
        {:error, :model_not_provided}
      end
    end

    @spec build_request(list(Message.t()), Message.t(), keyword()) :: map()
    defp build_request(messages, system_message, opts) do
      functions = Keyword.get(opts, :functions)
      tools = Utils.get_tools(functions, name())
      req_params = Keyword.get(opts, :request_params, %{})

      %{
        "messages" => Utils.map_messages(messages, name()),
        "system" => [format_system_message(system_message)]
      }
      |> maybe_add_tools(tools)
      |> Utils.merge_request_params(req_params)
      |> Utils.cleanup_body()
    end

    defp maybe_add_tools(request, nil), do: request

    defp maybe_add_tools(request, tools) do
      Map.put(request, "toolConfig", %{"tools" => tools})
    end

    @spec send_request(map(), String.t()) :: {:ok, map()} | {:error, term()}
    defp send_request(payload, model) do
      operation = %ExAws.Operation.JSON{
        data: payload,
        headers: [{"Content-Type", "application/json"}],
        http_method: :post,
        path: "/model/#{model}/converse",
        service: :"bedrock-runtime"
      }

      config = [service_override: :bedrock]
      ExAws.request(operation, config)
    end

    @spec send_stream_request(map(), String.t()) :: {:ok, map()}
    defp send_stream_request(payload, model) do
      unless Code.ensure_loaded?(EventStream) do
        raise "Bedrock streaming requires :ex_aws_bedrock in your mix dependencies"
      end

      operation = %ExAws.Operation.JSON{
        data: payload,
        headers: [{"Content-Type", "application/json"}],
        http_method: :post,
        path: "/model/#{model}/converse-stream",
        service: :"bedrock-runtime"
      }

      config = ExAws.Config.new(:"bedrock-runtime")

      # EventStream.stream_objects!/3 uses decode_chunk/1 which expects the
      # InvokeModelWithResponseStream format ({"bytes": "base64data"}).
      # The ConverseStream API sends raw JSON in the event body, so those
      # chunks come back as {:bad_chunk, binary, _}. We re-decode them here.
      stream =
        operation
        |> EventStream.stream_objects!([], config)
        |> Stream.flat_map(fn
          {:chunk, decoded} -> [decoded]
          {:bad_chunk, data, _reason} -> decode_converse_event(data)
          _ -> []
        end)

      stream_fn = fn -> stream end

      {:ok, %{response: stream_fn}}
    end

    # The ConverseStream API embeds JSON directly in the AWS event-stream
    # binary frame (no base64 "bytes" wrapper). Parse the frame, extract the
    # event type from the headers, and wrap the body so the chunk parser sees
    # the same shape as the non-streaming Converse response (e.g.
    # %{"contentBlockDelta" => %{...}}).
    @spec decode_converse_event(binary()) :: [map()]
    defp decode_converse_event(data), do: decode_converse_events(data, [])

    # A single HTTP chunk may contain multiple concatenated event-stream
    # messages (especially at stream start). Parse them one at a time.
    defp decode_converse_events(<<>>, acc), do: Enum.reverse(acc)

    defp decode_converse_events(
           <<message_total_length::32, headers_length::32, _prelude_crc::32,
             headers::binary-size(headers_length),
             body::binary-size(message_total_length - headers_length - 16), _message_crc::32,
             rest::binary>>,
           acc
         ) do
      event_type = extract_event_type(headers)

      case Jason.decode(body) do
        {:ok, payload} when is_map(payload) and is_binary(event_type) ->
          decode_converse_events(rest, [%{event_type => payload} | acc])

        {:ok, payload} when is_map(payload) ->
          decode_converse_events(rest, [payload | acc])

        _ ->
          decode_converse_events(rest, acc)
      end
    end

    defp decode_converse_events(_, acc), do: Enum.reverse(acc)

    # AWS event-stream binary header format — each header is:
    #   1 byte  — name length
    #   N bytes — name (UTF-8)
    #   1 byte  — value type
    #   variable — value (size depends on type)
    #
    # Value sizes by type:
    #   0,1 (bool)=0  2 (byte)=1  3 (short)=2  4 (int)=4
    #   5 (long)=8  6 (bytes)=2+N  7 (string)=2+N  8 (timestamp)=8  9 (uuid)=16
    defp extract_event_type(headers), do: parse_headers(headers)

    defp parse_headers(<<>>), do: nil

    # String header (type 7) — check if it's :event-type
    defp parse_headers(
           <<name_len::8, name::binary-size(name_len), 7::8, val_len::16,
             value::binary-size(val_len), rest::binary>>
         ) do
      if name == ":event-type", do: value, else: parse_headers(rest)
    end

    # Bytes header (type 6) — 2-byte length prefix + value
    defp parse_headers(
           <<name_len::8, _name::binary-size(name_len), 6::8, val_len::16,
             _value::binary-size(val_len), rest::binary>>
         ) do
      parse_headers(rest)
    end

    # Fixed-size header types — skip the known number of value bytes
    @header_value_sizes %{0 => 0, 1 => 0, 2 => 1, 3 => 2, 4 => 4, 5 => 8, 8 => 8, 9 => 16}

    defp parse_headers(
           <<name_len::8, _name::binary-size(name_len), type::8, rest::binary>>
         )
         when is_map_key(@header_value_sizes, type) do
      skip = Map.fetch!(@header_value_sizes, type)
      <<_::binary-size(skip), remaining::binary>> = rest
      parse_headers(remaining)
    end

    defp parse_headers(_), do: nil

    @spec format_system_message(Message.t()) :: map()
    defp format_system_message(%Message{type: :system, content: content}) do
      %{"text" => content}
    end

    @spec handle_response({:ok, map()} | {:error, map()}) :: {:ok, map()} | {:error, term}
    defp handle_response({:ok, %{"output" => %{"message" => _message}} = response}) do
      {:ok,
       %{
         response: response,
         input_tokens: get_in(response, ["usage", "inputTokens"]),
         output_tokens: get_in(response, ["usage", "outputTokens"])
       }}
    end

    defp handle_response({:error, resp}) do
      {:error, resp}
    end

    defp wrap_response(result, opts) do
      result
      |> ProviderResponse.Bedrock.new(opts)
      |> ProviderResponse.to_llm_response(opts)
    end
  end
end
