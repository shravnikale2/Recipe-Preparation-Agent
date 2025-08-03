# Recipe Dataset Directory

This directory should contain your recipe dataset file.

## Required File

Place your recipe dataset CSV file here with the name:
```
All_Recipe_Web_Scraping_Dataset.csv
```

## Expected CSV Structure

The CSV file should have the following columns (you may need to adjust the column names in `create_vector_db.py`):

- `RecipeName` - The name/title of the recipe
- `RecipeIngredientParts` - The ingredients list (can be comma-separated or Python list format)
- `RecipeInstructions` - The cooking instructions

## Example CSV Format

```csv
RecipeName,RecipeIngredientParts,RecipeInstructions
"Chocolate Chip Cookies","['2 cups flour', '1 cup sugar', '1/2 cup butter', 'chocolate chips']","Mix ingredients and bake at 350°F for 12 minutes"
"Pasta Salad","pasta, tomatoes, olive oil, basil","Cook pasta, mix with vegetables and dressing"
```

## Notes

- The script will automatically create this directory if it doesn't exist
- Make sure your CSV file matches the expected column names or update the column name variables in the script
- The script handles various ingredient formats (list strings, comma-separated text)