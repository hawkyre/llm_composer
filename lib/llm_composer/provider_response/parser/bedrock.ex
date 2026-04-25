defmodule LlmComposer.ProviderResponse.Parser.Bedrock do
  @moduledoc false

  alias LlmComposer.Cost.CostAssembler
  alias LlmComposer.FunctionCallExtractors
  alias LlmComposer.LlmResponse
  alias LlmComposer.Message

  @spec parse({:ok | :error, any()}, atom(), keyword()) ::
          {:ok, LlmResponse.t()} | {:error, term()}
  def parse({:error, resp}, _provider, _opts), do: {:error, resp}

  def parse({:ok, %{response: stream}} = raw_result, :bedrock, _opts) when is_function(stream) do
    {:ok,
     LlmResponse.new(%{
       provider: :bedrock,
       status: :ok,
       stream: stream,
       raw: raw_result
     })}
  end

  def parse({:ok, %{response: response}}, :bedrock, opts) do
    content = response["output"]["message"]["content"]
    role = String.to_existing_atom(response["output"]["message"]["role"])

    message_content =
      content
      |> Enum.flat_map(fn
        %{"text" => text} -> [text]
        _ -> []
      end)
      |> then(fn
        [] -> nil
        parts -> Enum.join(parts)
      end)

    {input_tokens, output_tokens} = CostAssembler.extract_tokens(:bedrock, response)
    cost_info = CostAssembler.get_cost_info(:bedrock, response, opts)
    function_calls = FunctionCallExtractors.from_bedrock_content(content)

    {:ok,
     LlmResponse.new(%{
       provider: :bedrock,
       status: :ok,
       main_response:
         Message.new(role, message_content, %{original: response["output"]["message"]}),
       function_calls: function_calls,
       input_tokens: input_tokens,
       output_tokens: output_tokens,
       cost_info: cost_info,
       raw: response
     })}
  end

  def parse(result, provider, _opts) do
    {:error,
     %{
       reason: :unhandled_response_format,
       provider: provider,
       response: result
     }}
  end
end
