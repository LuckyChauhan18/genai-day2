from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional
import os

load_dotenv()

# Base LLM
model = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

# Structured schema
class Review(TypedDict):
    key_themes: Annotated[list[str],"List key themes discussed in the review"]
    summary: Annotated[str,"A brief summary of review "]
    sentiment: Annotated[str,"Return sentiment of review either positive, negative, or neutral"]  # positive | negative | neutral
    pros:Annotated[Optional[list[str]],"List pros of the movie"]  # List of pros
    cons:Annotated[Optional[list[str]],"List cons of the movie"]  # List of cons
    name: Annotated[Optional[list[str]],"Name of the reviewer"]

# Structured LLM
structured_model = model.with_structured_output(Review)

# Invoke (NOT predict)
result = structured_model.invoke(
    """I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by Nitish Singh
""")


print(result)
print(result['sentiment'])
print(result['summary'])
