# 🧼 ETL Data Pipeline (Pandas + Scikit-Learn)

A complete automated ETL pipeline built using Python.
This pipeline streamlines the process of loading raw data, cleaning it, transforming it using Scikit-Learn, and saving the final processed dataset along with the fitted transformer.

🔧 What the Pipeline Does

- **Extract** → Load CSV input  
- **Transform** → Cleaning, preprocessing, scaling, encoding  
- **Load** → Save processed data as CSV + Parquet + joblib transformer  

 🚀 How to Run the Pipeline

1️⃣ Activate virtual environment
.venv\Scripts\activate

2️⃣ Run the ETL pipeline
python scripts/etl_pipeline.py

3️⃣ Run ETL on your specific file
python scripts/etl_pipeline.py --input data/raw.csv --output data/processed.csv

