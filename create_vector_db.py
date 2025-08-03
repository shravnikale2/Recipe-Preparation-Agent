import os
import pandas as pd
from dotenv import load_dotenv
from langchain.docstore.document import Document
from langchain.embeddings import IBMWatsonxEmbeddings # For IBM Granite embeddings
from langchain.vectorstores import FAISS

import nltk # For text processing (e.g., lemmatization)
from nltk.stem import WordNetLemmatizer
import re # For regular expressions (to clean ingredients)

# --- 1. Load Environment Variables ---
load_dotenv()

# Get IBM Cloud credentials from .env file
IBM_CLOUD_API_KEY = os.getenv("IBM_CLOUD_API_KEY")
WATSONX_AI_ENDPOINT = os.getenv("WATSONX_AI_ENDPOINT")
GRANITE_MODEL_ID = os.getenv("GRANITE_MODEL_ID")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID") # IMPORTANT: Get this from your Watsonx.ai project settings

if not all([IBM_CLOUD_API_KEY, WATSONX_AI_ENDPOINT, GRANITE_MODEL_ID, WATSONX_PROJECT_ID]):
    print("Error: Make sure all IBM Cloud credentials and project ID are set in your .env file.")
    exit()

# --- 2. Initialize NLTK Lemmatizer ---
lemmatizer = WordNetLemmatizer()

def normalize_ingredient(ingredient_text):
    """Cleans and normalizes an ingredient string."""
    ingredient_text = ingredient_text.lower()
    # Remove quantities, units, and descriptors (e.g., "2 cups", "chopped", "fresh")
    ingredient_text = re.sub(r'\d+\s*(cup|cups|oz|ounce|ounces|g|gram|grams|ml|milliliter|tablespoon|teaspoon|tbsp|tsp|pound|lb|large|small|medium|fresh|chopped|diced|sliced|minced|clove|sprig|leaves|stalk|can|cans|package|pkg|pinch|dash|handful|piece|pieces|fillet|whole|boneless|skinless|dry|dried|liquid|powdered|ground|a lot of|a little of|about)\w*', '', ingredient_text)
    ingredient_text = re.sub(r'\(.*?\)', '', ingredient_text) # Remove text in parentheses
    ingredient_text = re.sub(r'[^\w\s]', '', ingredient_text) # Remove punctuation
    ingredient_text = ingredient_text.strip()
    # Lemmatize (e.g., "tomatoes" -> "tomato")
    words = ingredient_text.split()
    lemmas = [lemmatizer.lemmatize(word) for word in words]
    return ' '.join(lemmas)

# --- 3. Load and Preprocess Your Recipe Data ---
print("Loading and preprocessing recipe data...")
try:
    # Assuming your CSV is in a 'data' folder
    df = pd.read_csv('data/All_Recipe_Web_Scraping_Dataset.csv')
except FileNotFoundError:
    print("Error: 'All_Recipe_Web_Scraping_Dataset.csv' not found. Make sure it's in a 'data/' directory.")
    exit()

documents = []
# Adjust column names based on your actual CSV's structure
# Common column names might be 'Recipe Name', 'Ingredients', 'Instructions'
# YOU MUST VERIFY THESE COLUMN NAMES IN YOUR CSV!
RECIPE_NAME_COL = 'RecipeName' # Example - CHECK YOUR CSV HEADER
INGREDIENTS_COL = 'RecipeIngredientParts' # Example - CHECK YOUR CSV HEADER
INSTRUCTIONS_COL = 'RecipeInstructions' # Example - CHECK YOUR CSV HEADER

# Drop rows where essential columns are missing
df.dropna(subset=[RECIPE_NAME_COL, INGREDIENTS_COL, INSTRUCTIONS_COL], inplace=True)

for index, row in df.iterrows():
    recipe_name = str(row[RECIPE_NAME_COL]) # Ensure it's string
    ingredients_raw = str(row[INGREDIENTS_COL]) # Ensure it's string
    instructions = str(row[INSTRUCTIONS_COL]) # Ensure it's string

    # Normalize ingredients - this is a crucial step!
    # Assuming ingredients_raw might be a string like "['flour', 'sugar']" or "flour, sugar"
    # You'll need to adapt this parsing based on how your ingredients column is formatted
    normalized_ingredients_list = []
    if ingredients_raw.startswith('[') and ingredients_raw.endswith(']'):
        # It's a string representation of a list
        try:
            # Safely evaluate the string as a Python list
            ingredients_parsed = eval(ingredients_raw)
            if isinstance(ingredients_parsed, list):
                for ing in ingredients_parsed:
                    normalized_ingredients_list.append(normalize_ingredient(ing))
        except:
            # Fallback if eval fails, treat as plain comma-separated string
            for ing in ingredients_raw.split(','):
                normalized_ingredients_list.append(normalize_ingredient(ing))
    else:
        # Assume comma-separated string
        for ing in ingredients_raw.split(','):
            normalized_ingredients_list.append(normalize_ingredient(ing))

    # Filter out empty or very short normalized ingredients
    normalized_ingredients_list = [ing for ing in normalized_ingredients_list if len(ing) > 1 and ' ' not in ing] # Basic filter for single words

    # Create the content for embedding
    # This is the text that the embedding model will process
    content = f"Title: {recipe_name}\nIngredients: {', '.join(normalized_ingredients_list)}\nInstructions: {instructions}"

    # Create a LangChain Document object
    doc = Document(
        page_content=content,
        metadata={
            "title": recipe_name,
            "normalized_ingredients": normalized_ingredients_list, # Store normalized list for filtering
            "raw_ingredients": ingredients_raw,
            "instructions": instructions
            # Add other metadata like 'prep_time', 'cook_time', 'dietary_tags' if available
        }
    )
    documents.append(doc)

print(f"Processed {len(documents)} recipe documents.")
if not documents:
    print("No documents were created. Check your CSV column names and data parsing logic.")
    exit()

# --- 4. Initialize IBM Granite Embedding Model ---
print("Initializing IBM Granite Embedding Model...")
try:
    embeddings_model = IBMWatsonxEmbeddings(
        model_id=GRANITE_MODEL_ID,
        url=WATSONX_AI_ENDPOINT,
        apikey=IBM_CLOUD_API_KEY,
        project_id=WATSONX_PROJECT_ID
    )
    # Test connection (optional, but good for debugging)
    _ = embeddings_model.embed_query("test embedding")
    print("IBM Granite Embedding Model initialized successfully.")
except Exception as e:
    print(f"Error initializing IBM Granite Embedding Model: {e}")
    print("Please check your IBM Cloud credentials, endpoint, model ID, and project ID.")
    exit()

# --- 5. Create the FAISS Vectorstore ---
print("Creating FAISS Vectorstore (this may take a while for large datasets)...")
try:
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings_model
    )
    print("FAISS Vectorstore created.")
except Exception as e:
    print(f"Error creating FAISS Vectorstore: {e}")
    print("This could be due to issues with the embedding model or data.")
    exit()

# --- 6. Save the FAISS Vectorstore Locally ---
FAISS_INDEX_DIR = "faiss_recipe_index"
print(f"Saving FAISS Vectorstore to ./{FAISS_INDEX_DIR} ...")
try:
    vectorstore.save_local(FAISS_INDEX_DIR)
    print(f"FAISS Vectorstore successfully saved to ./{FAISS_INDEX_DIR}")
    print("You can now zip the 'faiss_recipe_index' folder and upload it to IBM Cloud Object Storage.")
except Exception as e:
    print(f"Error saving FAISS Vectorstore: {e}")