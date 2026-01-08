# ===============================
# 1. Import required libraries
# ===============================
from flask import Flask, render_template, request
import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from google import genai

# ===============================
# 2. Initialize Flask app
# ===============================
app = Flask(__name__)

# ===============================
# 3. Load LAWS dataset (ONCE)
# ===============================
df = pd.read_csv("laws.csv")
laws = [row["fully_describe"] for _, row in df.iterrows()]

# ===============================
# 4. Load SentenceTransformer
# ===============================
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# ===============================
# 5. Build FAISS index
# ===============================
law_embeddings = embedder.encode(laws)
law_embeddings = np.array(law_embeddings).astype("float32")
faiss.normalize_L2(law_embeddings)

dimension = law_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(law_embeddings)

# ===============================
# 6. Load Gemini API client
# ===============================
client = genai.Client(
    api_key="AIzaSyB87D3PBj5MSMUALvbA9kXdfYhFsPUKM-s"  
)

# ===============================
# 7. Flask Route
# ===============================
@app.route("/", methods=["GET", "POST"])
def index_page():

    matched_law = None
    similarity_score = None
    explanation = None
    query_text = ""  # ✅ store user input

    if request.method == "POST":
        query_text = request.form.get("query")

        # Convert query to embedding
        query_embedding = embedder.encode([query_text])
        query_embedding = np.array(query_embedding).astype("float32")
        faiss.normalize_L2(query_embedding)

        # FAISS search
        distances, indices = index.search(query_embedding, k=1)
        matched_law = laws[indices[0][0]]
        similarity_score = float(distances[0][0])

        # Gemini explanation
        prompt = f"""
        Explain the following law in simple words (max 50 words):

        {matched_law}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        explanation = response.text

    return render_template(
        "index.html",
        law=matched_law,
        score=similarity_score,
        explanation=explanation,
        query=query_text  # ✅ send query back
    )

# ===============================
# 8. Run Flask app
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
