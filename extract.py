import json

with open("Heart_Disease_Prediction(using_logistic_Regression).ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [cell["source"] for cell in nb.get("cells", []) if cell["cell_type"] == "code"]

with open("extracted_code.py", "w", encoding="utf-8") as f:
    for cell in code_cells:
        if isinstance(cell, list):
            f.write("".join(cell))
        else:
            f.write(cell)
        f.write("\n\n")
