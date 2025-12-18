import os
import sys

print("🔍 DIAGNOSTIC TOOL - Cek Data Produk CSV")
print("=" * 60)

# 1. Cek file exists
csv_file = 'data_produk.csv'
print(f"\n1️⃣ Checking if '{csv_file}' exists...")
if os.path.exists(csv_file):
    print(f"   ✅ File found!")
    print(f"   📁 Location: {os.path.abspath(csv_file)}")
    print(f"   📊 Size: {os.path.getsize(csv_file)} bytes")
else:
    print(f"   ❌ File NOT found!")
    print(f"   📁 Current directory: {os.getcwd()}")
    print(f"   📄 Files in directory:")
    for f in os.listdir('.'):
        print(f"      • {f}")
    sys.exit(1)

# 2. Try import pandas
print(f"\n2️⃣ Checking pandas installation...")
try:
    import pandas as pd
    print(f"   ✅ Pandas installed (version {pd.__version__})")
except ImportError:
    print(f"   ❌ Pandas NOT installed!")
    print(f"   💡 Install with: pip install pandas")
    sys.exit(1)

# 3. Try load CSV
print(f"\n3️⃣ Trying to load CSV...")
try:
    df = pd.read_csv(csv_file)
    print(f"   ✅ CSV loaded successfully!")
    print(f"   📊 Rows: {len(df)}")
    print(f"   📋 Columns: {list(df.columns)}")
except Exception as e:
    print(f"   ❌ Error loading CSV: {e}")
    sys.exit(1)

# 4. Check required columns
print(f"\n4️⃣ Checking required columns...")
required_cols = ['item_name', 'description', 'category', 'price', 'colour', 'shop_name']
missing_cols = [col for col in required_cols if col not in df.columns]

if not missing_cols:
    print(f"   ✅ All required columns present!")
else:
    print(f"   ❌ Missing columns: {missing_cols}")
    print(f"   📋 Available columns: {list(df.columns)}")

# 5. Show sample data
print(f"\n5️⃣ Sample data (first 3 rows):")
print(df.head(3).to_string())

# 6. Try import product_data
print(f"\n6️⃣ Testing product_data module...")
try:
    from product_data import init_product_db, product_db
    print(f"   ✅ Module imported successfully!")
    
    # Try initialize
    db = init_product_db(csv_file)
    print(f"   ✅ Database initialized!")
    
    # Try basic operations
    categories = db.get_all_categories()
    print(f"   ✅ Found {len(categories)} categories")
    
    shops = db.get_all_shops()
    print(f"   ✅ Found {len(shops)} shops")
    
except Exception as e:
    print(f"   ❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ ALL CHECKS PASSED! Your setup is ready!")
print("=" * 60)
print("\n💡 You can now run: python chat.py")