from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# --- Tools (LangChain @tool decorator) ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Agent Loop ---


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        # If no tool calls, this is the final answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call — force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Result] {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
    
    
    
"""     This code demonstrates how to build a custom Tool-Calling AI Agent using LangChain's bind_tools() method. The main purpose of this application is to create a shopping assistant that can retrieve product prices and apply discounts using external Python tools instead of allowing the LLM to guess prices or calculate discounts itself.

First, I used load_dotenv() from python-dotenv to load environment variables from the .env file. Then, I imported init_chat_model to initialize the LLM, tool to convert Python functions into LangChain tools, and HumanMessage, SystemMessage, and ToolMessage to manage the conversation using structured messages. I also imported traceable from LangSmith to trace and monitor the agent's execution. I defined MAX_ITERATIONS = 10 to limit the number of times the agent can execute its reasoning and tool-calling loop, and MODEL = "qwen3:1.7b" to specify the Ollama model.

Next, I created two tools using the @tool decorator. The first tool, get_product_price(), accepts a product name and retrieves its price from a predefined product catalog. For example, if the user asks for a laptop price, it returns 1299.99. The second tool, apply_discount(), accepts the product price and discount tier, such as bronze, silver, or gold, and calculates the final price based on the corresponding discount percentage. I used the @tool decorator because it converts normal Python functions into tools that the LLM can understand and invoke through tool calling.

After defining the tools, I created the run_agent() function to implement the agent execution workflow. I collected both tools into a list and created a dictionary called tools_dict to map tool names to their corresponding Python functions. Then, I initialized the Qwen model using init_chat_model() with Ollama and set temperature=0 to make the responses more consistent. I used llm.bind_tools(tools) to bind the available tools to the LLM. This allows the model to understand which tools are available, their descriptions, and the arguments required to call them. However, binding tools does not execute them automatically.

I then created the messages list containing a SystemMessage and a HumanMessage. The system message defines the agent's role as a shopping assistant and provides strict instructions. For example, the agent must retrieve the actual product price before applying a discount, must not calculate discounts independently, and must ask the user for a discount tier if one is not provided. The human message contains the actual user query.

The most important part of this implementation is the agent loop. I used a for loop with a maximum of 10 iterations to repeatedly execute the LLM and tool-calling process. Inside the loop, I called llm_with_tools.invoke(messages) to send the conversation history to the LLM. Then, I accessed ai_message.tool_calls to check whether the model requested any tool execution. If there are no tool calls, the agent considers the response to be the final answer and returns it.

If the LLM requests a tool, I extract the tool name, arguments, and tool call ID. Using tools_dict, I identify the corresponding Python function and execute it with tool_to_use.invoke(tool_args). The returned value is called the observation, which represents the tool execution result. I then append the AI message and a ToolMessage containing the tool result to the conversation history. The ToolMessage uses the same tool call ID to associate the result with the original tool request. This allows the LLM to receive the tool output and decide what action to perform next.

For example, when the user asks, "What is the price of a laptop after applying a gold discount?", the agent first calls get_product_price() to retrieve the laptop price of $1,299.99. After receiving the price, it calls apply_discount() with the gold discount tier of 23%. The tool calculates the final price as $1,000.99. The agent then receives this result and generates the final response.

Finally, I used the @traceable decorator on run_agent() to integrate LangSmith tracing. This helps monitor the agent execution, inspect inputs and outputs, and debug the workflow. The if __name__ == "__main__" block is used to execute the application when the Python file is run directly.

Overall, this implementation demonstrates how to build a custom AI agent using LangChain's bind_tools() method. Instead of relying on a predefined agent execution function, I manually implemented the agent loop, including tool selection, tool execution, observations, message management, and final response generation. This is also an example of the ReAct-style workflow (Reasoning, Acting, and Observing), where the LLM decides which tool to call, receives the result, and continues until it generates the final answer. """