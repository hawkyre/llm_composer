defmodule LlmComposer.ProviderStreamChunk.Parser.Bedrock do
  @moduledoc false

  alias LlmComposer.StreamChunk

  @spec parse(map(), atom(), keyword()) :: {:ok, StreamChunk.t()} | :skip

  # Text delta
  def parse(
        %{"contentBlockDelta" => %{"delta" => %{"text" => text}}} = raw,
        _provider,
        _opts
      ) do
    {:ok,
     %StreamChunk{
       provider: :bedrock,
       type: :text_delta,
       text: text,
       raw: raw
     }}
  end

  # Tool call start — contentBlockStart with toolUse
  def parse(
        %{"contentBlockStart" => %{"start" => %{"toolUse" => tool_use}}} = raw,
        _provider,
        _opts
      ) do
    {:ok,
     %StreamChunk{
       provider: :bedrock,
       type: :tool_call_delta,
       tool_call: %{
         "type" => "tool_call_started",
         "toolUseId" => tool_use["toolUseId"],
         "name" => tool_use["name"]
       },
       raw: raw
     }}
  end

  # Tool call argument delta
  def parse(
        %{"contentBlockDelta" => %{"delta" => %{"toolUse" => %{"input" => input}}}} = raw,
        _provider,
        _opts
      ) do
    {:ok,
     %StreamChunk{
       provider: :bedrock,
       type: :tool_call_delta,
       tool_call: %{
         "type" => "tool_call_arguments_delta",
         "input_delta" => input
       },
       raw: raw
     }}
  end

  # Message stop — done
  def parse(%{"messageStop" => %{"stopReason" => stop_reason}} = raw, _provider, _opts) do
    {:ok,
     %StreamChunk{
       provider: :bedrock,
       type: :done,
       metadata: %{finish_reason: stop_reason},
       raw: raw
     }}
  end

  # Usage / metadata event
  def parse(%{"metadata" => %{"usage" => usage}} = raw, _provider, _opts) do
    {:ok,
     %StreamChunk{
       provider: :bedrock,
       type: :usage,
       usage: format_usage(usage),
       raw: raw
     }}
  end

  # Everything else (messageStart, contentBlockStop, etc.)
  def parse(_, _, _), do: :skip

  defp format_usage(%{
         "inputTokens" => input,
         "outputTokens" => output,
         "totalTokens" => total
       }) do
    %{input_tokens: input, output_tokens: output, total_tokens: total}
  end

  defp format_usage(%{"inputTokens" => input, "outputTokens" => output}) do
    %{input_tokens: input, output_tokens: output, total_tokens: input + output}
  end

  defp format_usage(_), do: nil
end
