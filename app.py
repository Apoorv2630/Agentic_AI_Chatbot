import uvicorn
from fastapi import FastAPI, Request
from src.graphs.graph_builder import GraphBuilder
from src.llms.groqllm import GroqLLM
from youtube_transcript_api import YouTubeTranscriptApi
from pytube import extract
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

# Helper: extract transcript text from a YouTube video
def get_youtube_transcript(youtube_url: str) -> str:
    try:
        video_id = extract.video_id(youtube_url)
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join([t["text"] for t in transcript])
        return text
    except Exception as e:
        print(f"Transcript Error: {e}")
        return ""

@app.post("/blogs")
async def create_blogs(request: Request):
    data = await request.json()
    youtube_url = data.get("youtube_url", "")
    language = data.get("language", "")

    if not youtube_url or not language:
        return {"error": "Please provide both youtube_url and language."}

    # Get transcript from YouTube
    transcript_text = get_youtube_transcript(youtube_url)
    if not transcript_text:
        return {"error": "Unable to fetch transcript for the given YouTube URL."}

    # Get LLM
    groqllm = GroqLLM()
    llm = groqllm.get_llm()

    # Use graph to generate blog
    graph_builder = GraphBuilder(llm)
    graph = graph_builder.setup_graph(usecase="youtube_blog")

    # You can define in GraphBuilder how to handle "youtube_blog"
    state = graph.invoke({
        "content": transcript_text,
        "current_language": language.lower()
    })

    return {"blog": state}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
