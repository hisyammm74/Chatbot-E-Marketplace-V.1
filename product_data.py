import pandas as pd
import re
import os

class ProductDatabase:
    def __init__(self, csv_path='data_produk.csv'):
        """Inisialisasi database produk dari CSV"""
        try:
            # Cek apakah file ada
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"File '{csv_path}' tidak ditemukan di {os.path.abspath(csv_path)}")
            
            # Baca CSV dengan encoding UTF-8
            self.df = pd.read_csv(csv_path, encoding='utf-8')
            
            # Normalisasi nama kolom (lowercase dan strip whitespace)
            self.df.columns = self.df.columns.str.lower().str.strip()
            
            # Validasi kolom yang dibutuhkan
            required_columns = ['item_name', 'description', 'category', 'price', 'colour', 'shop_name']
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            
            if missing_columns:
                raise ValueError(f"Kolom berikut tidak ditemukan dalam CSV: {missing_columns}")
            
            # Bersihkan data
            self.df['item_name'] = self.df['item_name'].fillna('').astype(str)
            self.df['description'] = self.df['description'].fillna('').astype(str)
            self.df['category'] = self.df['category'].fillna('').astype(str)
            self.df['colour'] = self.df['colour'].fillna('').astype(str)
            self.df['shop_name'] = self.df['shop_name'].fillna('').astype(str)
            
            # Konversi price ke numeric
            self.df['price'] = pd.to_numeric(self.df['price'], errors='coerce').fillna(0)
            
            print(f"✓ Berhasil memuat {len(self.df)} produk dari database")
            
        except Exception as e:
            print(f"❌ Error saat inisialisasi database: {e}")
            raise
        
    def search_product(self, keyword):
        """Cari produk berdasarkan keyword di semua kolom"""
        keyword = keyword.lower()
        mask = self.df.apply(lambda row: keyword in str(row).lower(), axis=1)
        results = self.df[mask]
        return results.to_dict('records') if not results.empty else []
    
    def get_product_by_name(self, name):
        """Ambil produk berdasarkan nama (exact atau partial match)"""
        name = name.lower()
        # Coba exact match dulu
        exact_match = self.df[self.df['item_name'].str.lower() == name]
        if not exact_match.empty:
            return exact_match.iloc[0].to_dict()
        
        # Kalau tidak ada, coba partial match
        partial_match = self.df[self.df['item_name'].str.lower().str.contains(name, na=False, regex=False)]
        if not partial_match.empty:
            return partial_match.iloc[0].to_dict()
        
        return None
    
    def get_products_by_category(self, category):
        """Ambil produk berdasarkan kategori"""
        category = category.lower()
        results = self.df[self.df['category'].str.lower().str.contains(category, na=False, regex=False)]
        return results.to_dict('records')
    
    def get_products_by_shop(self, shop_name):
        """Ambil produk berdasarkan nama toko"""
        shop_name = shop_name.lower()
        results = self.df[self.df['shop_name'].str.lower().str.contains(shop_name, na=False, regex=False)]
        return results.to_dict('records')
    
    def get_products_by_price_range(self, min_price=0, max_price=float('inf')):
        """Ambil produk berdasarkan range harga"""
        results = self.df[(self.df['price'] >= min_price) & (self.df['price'] <= max_price)]
        return results.to_dict('records')
    
    def get_all_categories(self):
        """Ambil semua kategori unik"""
        categories = self.df['category'].unique()
        # Filter kategori yang tidak kosong
        return [cat for cat in categories if cat and str(cat).strip()]
    
    def get_all_shops(self):
        """Ambil semua nama toko unik"""
        shops = self.df['shop_name'].unique()
        # Filter toko yang tidak kosong
        return [shop for shop in shops if shop and str(shop).strip()]
    
    def get_product_details(self, item_name):
        """Format detail produk untuk response chatbot"""
        product = self.get_product_by_name(item_name)
        if product:
            return f"""
📦 Nama: {product['item_name']}
📝 Deskripsi: {product['description']}
🏷️ Kategori: {product['category']}
💰 Harga: Rp {product['price']:,.0f}
🎨 Warna: {product['colour']}
🏪 Toko: {product['shop_name']}
"""
        return None
    
    def format_product_list(self, products, limit=5):
        """Format list produk untuk response chatbot"""
        if not products:
            return "Maaf, produk tidak ditemukan."
        
        result = f"Ditemukan {len(products)} produk:\n\n"
        for i, p in enumerate(products[:limit], 1):
            price = p.get('price', 0)
            result += f"{i}. {p['item_name']} - Rp {price:,.0f} ({p['shop_name']})\n"
        
        if len(products) > limit:
            result += f"\n... dan {len(products) - limit} produk lainnya."
        
        return result
    
    def extract_price_from_query(self, query):
        """Ekstrak informasi harga dari query (contoh: 'di bawah 100000')"""
        query = query.lower()
        
        # Pattern untuk harga (hapus titik dan koma, ambil angka)
        price_pattern = r'\d+'
        prices = re.findall(price_pattern, query.replace('.', '').replace(',', ''))
        
        if 'di bawah' in query or 'kurang dari' in query or 'maksimal' in query or 'maksimum' in query:
            if prices:
                return (0, int(prices[0]))
        elif 'di atas' in query or 'lebih dari' in query or 'minimal' in query or 'minimum' in query:
            if prices:
                return (int(prices[0]), float('inf'))
        elif 'antara' in query or 'sampai' in query:
            if len(prices) >= 2:
                return (int(prices[0]), int(prices[1]))
        
        return None

# Instance global untuk digunakan di chat.py
product_db = None

def init_product_db(csv_path='data_produk.csv'):
    """Inisialisasi database produk"""
    global product_db
    try:
        product_db = ProductDatabase(csv_path)
        return product_db
    except Exception as e:
        print(f"❌ Gagal inisialisasi database: {e}")
        product_db = None
        raise