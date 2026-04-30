defmodule LlmComposer.Providers.BedrockTest do
  use ExUnit.Case, async: true

  alias LlmComposer.FunctionCall
  alias LlmComposer.FunctionCallExtractors
  alias LlmComposer.FunctionCallHelpers
  alias LlmComposer.Message
  alias LlmComposer.ProviderResponse.Parser.Bedrock
  alias LlmComposer.Providers.Utils

  # --- Utils.map_messages/2 for :bedrock ---

  describe "Utils.map_messages/2 for :bedrock" do
    test "maps user messages" do
      messages = [%Message{type: :user, content: "hello"}]

      assert [%{"role" => "user", "content" => [%{"text" => "hello"}]}] =
               Utils.map_messages(messages, :bedrock)
    end

    test "maps assistant messages without tool calls" do
      messages = [%Message{type: :assistant, content: "hi there", metadata: %{}}]

      assert [%{"role" => "assistant", "content" => [%{"text" => "hi there"}]}] =
               Utils.map_messages(messages, :bedrock)
    end

    test "maps assistant messages with tool calls" do
      tool_calls = [
        %FunctionCall{
          id: "tool-1",
          name: "get_weather",
          arguments: ~s({"location":"NYC"}),
          type: "function",
          metadata: %{},
          result: nil
        }
      ]

      messages = [
        %Message{
          type: :assistant,
          content: "Let me check",
          metadata: %{tool_calls: tool_calls}
        }
      ]

      [mapped] = Utils.map_messages(messages, :bedrock)
      assert mapped["role"] == "assistant"
      assert length(mapped["content"]) == 2

      text_block = Enum.find(mapped["content"], &Map.has_key?(&1, "text"))
      tool_block = Enum.find(mapped["content"], &Map.has_key?(&1, "toolUse"))

      assert text_block["text"] == "Let me check"
      assert tool_block["toolUse"]["toolUseId"] == "tool-1"
      assert tool_block["toolUse"]["name"] == "get_weather"
      assert tool_block["toolUse"]["input"] == %{"location" => "NYC"}
    end

    test "maps tool_result messages" do
      messages = [
        %Message{
          type: :tool_result,
          content: "sunny, 72F",
          metadata: %{"tool_call_id" => "tool-1"}
        }
      ]

      [mapped] = Utils.map_messages(messages, :bedrock)
      assert mapped["role"] == "user"
      [block] = mapped["content"]
      assert block["toolResult"]["toolUseId"] == "tool-1"
      assert block["toolResult"]["content"] == [%{"text" => "sunny, 72F"}]
    end

    test "merges consecutive tool_result messages into one user message" do
      messages = [
        %Message{
          type: :tool_result,
          content: "sunny, 72F",
          metadata: %{"tool_call_id" => "tool-1"}
        },
        %Message{
          type: :tool_result,
          content: "10mph wind",
          metadata: %{"tool_call_id" => "tool-2"}
        }
      ]

      result = Utils.map_messages(messages, :bedrock)
      assert length(result) == 1
      [merged] = result
      assert merged["role"] == "user"
      assert length(merged["content"]) == 2
      [b1, b2] = merged["content"]
      assert b1["toolResult"]["toolUseId"] == "tool-1"
      assert b2["toolResult"]["toolUseId"] == "tool-2"
    end

    test "does not merge tool_result with regular user message" do
      messages = [
        %Message{type: :user, content: "hi"},
        %Message{
          type: :tool_result,
          content: "sunny",
          metadata: %{"tool_call_id" => "tool-1"}
        }
      ]

      result = Utils.map_messages(messages, :bedrock)
      assert length(result) == 2
      [u1, u2] = result
      assert u1["content"] == [%{"text" => "hi"}]
      assert hd(u2["content"])["toolResult"]["toolUseId"] == "tool-1"
    end

    test "filters out system messages" do
      messages = [
        %Message{type: :system, content: "You are helpful"},
        %Message{type: :user, content: "hi"}
      ]

      result = Utils.map_messages(messages, :bedrock)
      assert length(result) == 1
      assert hd(result)["role"] == "user"
    end
  end

  # --- Utils.get_tools/2 for :bedrock ---

  describe "Utils.get_tools/2 for :bedrock" do
    test "transforms functions to bedrock toolSpec format" do
      functions = [
        %LlmComposer.Function{
          name: "get_weather",
          description: "Get weather info",
          schema: %{"type" => "object", "properties" => %{"location" => %{"type" => "string"}}},
          mf: {__MODULE__, :noop}
        }
      ]

      [tool] = Utils.get_tools(functions, :bedrock)
      assert tool["toolSpec"]["name"] == "get_weather"
      assert tool["toolSpec"]["description"] == "Get weather info"
      assert tool["toolSpec"]["inputSchema"]["json"]["type"] == "object"
    end

    test "returns nil for nil functions" do
      assert Utils.get_tools(nil, :bedrock) == nil
    end
  end

  # --- FunctionCallExtractors.from_bedrock_content/1 ---

  describe "FunctionCallExtractors.from_bedrock_content/1" do
    test "extracts single tool use" do
      content = [
        %{
          "toolUse" => %{
            "toolUseId" => "tool-abc",
            "name" => "get_weather",
            "input" => %{"location" => "NYC"}
          }
        }
      ]

      [call] = FunctionCallExtractors.from_bedrock_content(content)
      assert call.id == "tool-abc"
      assert call.name == "get_weather"
      assert call.arguments == ~s({"location":"NYC"})
      assert call.type == "function"
    end

    test "extracts multiple tool uses" do
      content = [
        %{"text" => "I'll check both"},
        %{
          "toolUse" => %{
            "toolUseId" => "t1",
            "name" => "get_weather",
            "input" => %{"location" => "NYC"}
          }
        },
        %{
          "toolUse" => %{
            "toolUseId" => "t2",
            "name" => "get_time",
            "input" => %{"timezone" => "EST"}
          }
        }
      ]

      calls = FunctionCallExtractors.from_bedrock_content(content)
      assert length(calls) == 2
      assert Enum.map(calls, & &1.id) == ["t1", "t2"]
    end

    test "returns nil for text-only content" do
      content = [%{"text" => "Just text"}]
      assert FunctionCallExtractors.from_bedrock_content(content) == nil
    end

    test "returns nil for nil" do
      assert FunctionCallExtractors.from_bedrock_content(nil) == nil
    end
  end

  # --- Parser.Bedrock.parse/3 ---

  describe "Bedrock.parse/3" do
    test "parses text-only response" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [%{"text" => "Hello!"}]
          }
        },
        "usage" => %{"inputTokens" => 10, "outputTokens" => 5}
      }

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, [])

      assert result.main_response.content == "Hello!"
      assert result.main_response.type == :assistant
      assert result.function_calls == nil
      assert result.input_tokens == 10
      assert result.output_tokens == 5
      assert result.provider == :bedrock
    end

    test "parses response with text and toolUse" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [
              %{"text" => "Let me check"},
              %{
                "toolUse" => %{
                  "toolUseId" => "tool-123",
                  "name" => "get_weather",
                  "input" => %{"location" => "NYC"}
                }
              }
            ]
          }
        },
        "usage" => %{"inputTokens" => 20, "outputTokens" => 15}
      }

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, [])

      assert result.main_response.content == "Let me check"
      assert length(result.function_calls) == 1
      [call] = result.function_calls
      assert call.id == "tool-123"
      assert call.name == "get_weather"
    end

    test "parses response with toolUse only (no text)" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [
              %{
                "toolUse" => %{
                  "toolUseId" => "tool-456",
                  "name" => "search",
                  "input" => %{"query" => "elixir"}
                }
              }
            ]
          }
        },
        "usage" => %{"inputTokens" => 5, "outputTokens" => 3}
      }

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, [])

      assert result.main_response.content == nil
      assert length(result.function_calls) == 1
    end

    test "concatenates multiple text blocks" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [
              %{"text" => "Hello"},
              %{"text" => " world"}
            ]
          }
        },
        "usage" => %{"inputTokens" => 5, "outputTokens" => 3}
      }

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, [])

      assert result.main_response.content == "Hello world"
    end

    test "returns error for error responses" do
      assert {:error, "something went wrong"} =
               Bedrock.parse({:error, "something went wrong"}, :bedrock, [])
    end
  end

  # --- CostAssembler for :bedrock ---

  describe "CostAssembler.extract_tokens/2 for :bedrock" do
    alias LlmComposer.Cost.CostAssembler

    test "extracts input and output tokens" do
      raw = %{"usage" => %{"inputTokens" => 42, "outputTokens" => 18}}
      assert {42, 18} = CostAssembler.extract_tokens(:bedrock, raw)
    end

    test "defaults to zero when usage is missing" do
      assert {0, 0} = CostAssembler.extract_tokens(:bedrock, %{})
    end

    test "defaults individual tokens to zero when keys are missing" do
      raw = %{"usage" => %{"inputTokens" => 10}}
      assert {10, 0} = CostAssembler.extract_tokens(:bedrock, raw)
    end
  end

  describe "CostAssembler.get_cost_info/3 for :bedrock" do
    alias LlmComposer.Cost.CostAssembler

    test "returns nil when track_costs is not set" do
      raw = %{"usage" => %{"inputTokens" => 10, "outputTokens" => 5}}
      assert CostAssembler.get_cost_info(:bedrock, raw, []) == nil
    end

    test "returns CostInfo with tokens when track_costs is true" do
      raw = %{"usage" => %{"inputTokens" => 100, "outputTokens" => 50}}
      opts = [track_costs: true, model: "anthropic.claude-3-haiku"]

      cost_info = CostAssembler.get_cost_info(:bedrock, raw, opts)
      assert cost_info.provider_name == :bedrock
      assert cost_info.provider_model == "anthropic.claude-3-haiku"
      assert cost_info.input_tokens == 100
      assert cost_info.output_tokens == 50
      assert cost_info.total_tokens == 150
    end

    test "calculates costs when explicit pricing is provided" do
      raw = %{"usage" => %{"inputTokens" => 1_000_000, "outputTokens" => 500_000}}

      opts = [
        track_costs: true,
        model: "anthropic.claude-3-haiku",
        input_price_per_million: "0.25",
        output_price_per_million: "1.25"
      ]

      cost_info = CostAssembler.get_cost_info(:bedrock, raw, opts)
      assert Decimal.equal?(cost_info.input_cost, Decimal.new("0.25"))
      assert Decimal.equal?(cost_info.output_cost, Decimal.new("0.625"))
    end
  end

  describe "Bedrock.parse/3 streaming" do
    test "returns LlmResponse with stream when response is a function" do
      stream_fn = fn -> Stream.map(["a", "b"], & &1) end

      {:ok, result} =
        Bedrock.parse({:ok, %{response: stream_fn}}, :bedrock, [])

      assert result.provider == :bedrock
      assert result.status == :ok
      assert is_function(result.stream)
      assert Enum.to_list(result.stream.()) == ["a", "b"]
    end

    test "preserves raw result in streaming response" do
      stream_fn = fn -> [] end
      raw = {:ok, %{response: stream_fn}}

      {:ok, result} = Bedrock.parse(raw, :bedrock, [])

      assert result.raw == raw
    end
  end

  describe "Bedrock cost_info integration" do
    test "passes cost_info through when track_costs is set" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [%{"text" => "Hello!"}]
          }
        },
        "usage" => %{"inputTokens" => 10, "outputTokens" => 5}
      }

      opts = [track_costs: true, model: "anthropic.claude-3-haiku"]

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, opts)

      assert result.cost_info != nil
      assert result.cost_info.input_tokens == 10
      assert result.cost_info.output_tokens == 5
      assert result.cost_info.provider_name == :bedrock
    end

    test "cost_info is nil when track_costs is not set" do
      response = %{
        "output" => %{
          "message" => %{
            "role" => "assistant",
            "content" => [%{"text" => "Hello!"}]
          }
        },
        "usage" => %{"inputTokens" => 10, "outputTokens" => 5}
      }

      {:ok, result} =
        Bedrock.parse({:ok, %{response: response}}, :bedrock, [])

      assert result.cost_info == nil
    end
  end

  # --- FunctionCallHelpers integration ---

  describe "FunctionCallHelpers round-trip through bedrock map_messages" do
    test "tool_result messages from FunctionCallHelpers map correctly" do
      executed_calls = [
        %FunctionCall{
          id: "tool-1",
          name: "get_weather",
          arguments: ~s({"location":"NYC"}),
          type: "function",
          metadata: %{},
          result: "sunny, 72F"
        }
      ]

      tool_messages = FunctionCallHelpers.build_tool_result_messages(executed_calls)
      mapped = Utils.map_messages(tool_messages, :bedrock)

      assert length(mapped) == 1
      [msg] = mapped
      assert msg["role"] == "user"
      [block] = msg["content"]
      assert block["toolResult"]["toolUseId"] == "tool-1"
      assert block["toolResult"]["content"] == [%{"text" => "sunny, 72F"}]
    end
  end
end
