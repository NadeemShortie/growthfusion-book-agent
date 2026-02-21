"""
db_setup.py  —  Run once to initialise the database.
Usage: python db_setup.py
"""
import sys
import os

# Allow running from any directory
sys.path.insert(0, os.path.dirname(__file__))
from database import create_schema, STORE_FILE

if __name__ == "__main__":
    store = sys.argv[1] if len(sys.argv) > 1 else STORE_FILE
    create_schema(store)
