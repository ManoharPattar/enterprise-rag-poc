import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data"))
DB_PATH = os.path.join(DATA_DIR, "rag_database.sqlite")

SOURCES_CONFIG = {
    "tables": [
        {
            "table_name": "superstore_sales",
            "file_path": os.path.join(DATA_DIR, "Superstore Dataset.xlsx"),
            "sheet_name": 0,  # First sheet for .xlsx; ignored for .csv
            "allowed_roles": ["admin", "analyst"],
            "restricted_columns": ["Profit", "Discount"],  # Blocked for non-admin roles
            "description": "Superstore orders, customers, regions, product categories, sales, quantities, discounts, and profit metrics."
        },
        # Add more Excel/CSV tables here:
        {
             "table_name": "hr_attrition",
            "file_path": os.path.join(DATA_DIR, "IBM_HR_Attrition_Enhanced.csv"),
            "allowed_roles": ["admin"],
             "restricted_columns": ["MonthlyIncome", "HourlyRate"],
            "description": "Employee attrition, department, role, and compensation records."
        },
          # Add more Excel/CSV tables here:
                # {
                #     "table_name": "hr_attrition",
                #     "file_path": os.path.join(DATA_DIR, "IBM_HR_Attrition_Enhanced.csv"),
                #     "allowed_roles": ["admin"],
                #     "restricted_columns": ["MonthlyIncome", "HourlyRate"],
                #     "description": "Employee attrition, department, role, and compensation records."
                # }
    ],
    "pdfs": [
        {
            "path": os.path.join(DATA_DIR, "wnr854t_setup_manual.pdf"),
            "doc_type": "manual",
            "allowed_roles": ["employee", "analyst", "admin"]
        },
        {
            "path": os.path.join(DATA_DIR, "Employee-Handbook.pdf"),
            "doc_type": "manual",
            "allowed_roles": ["employee", "analyst", "admin"]
         },
        # Add more PDFs here
    ],
    "web_urls": [
        {
            "url": "https://en.wikipedia.org/wiki/Infinite_context",
            "doc_type": "reference",
            "allowed_roles": ["employee", "analyst", "admin"]
        },
        # Add more web URLs here
    ]
}