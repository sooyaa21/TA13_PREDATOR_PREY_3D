
import sys
from pathlib import Path

# Menghubungkan folder utama project
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Mengimpor aplikasi Flask
from app import app
