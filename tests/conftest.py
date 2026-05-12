"""
Pytest umumiy sozlamalari.
"""

import os
import sys

# src papkasini Python path'ga qo'shish (testlar src'dan import qilishi uchun)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(PROJECT_ROOT, 'src')
sys.path.insert(0, SRC_PATH)