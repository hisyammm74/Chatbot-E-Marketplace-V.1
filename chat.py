import random
import json
import re
import os
import sys

import torch

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load intents
with open('intents.json', 'r', encoding='utf-8') as json_data:
    intents = json.load(json_data)

# Load model
FILE = "data.pth"
data = torch.load(FILE, weights_only=True)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data['all_words']
tags = data['tags']
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

# Inisialisasi database produk dengan error handling yang lebih baik
print("\n" + "="*60)
print("🔄 Memuat Database Produk...")
print("="*60)

# Path CSV file
csv_file = 'data_produk.csv'
csv_path = os.path.abspath(csv_file)

print(f"📁 Mencari file CSV di: {csv_path}")
print(f"📂 Directory saat ini: {os.getcwd()}")

# Cek apakah file ada
if not os.path.exists(csv_file):
    print(f"\n❌ ERROR: File '{csv_file}' tidak ditemukan!")
    print(f"\n📄 File yang ada di directory:")
    for f in os.listdir('.'):
        if f.endswith('.csv'):
            print(f"   • {f}")
    print("\n⚠️  Chatbot akan berjalan TANPA fitur produk database.")
    print("="*60 + "\n")
    product_db = None
else:
    try:
        # Import module product_data
        from product_data import init_product_db, product_db as _product_db
        
        # Inisialisasi database
        product_db = init_product_db(csv_file)
        
        print(f"✅ Database produk berhasil dimuat!")
        print(f"📊 Total produk: {len(product_db.df)}")
        print(f"📦 Total kategori: {len(product_db.get_all_categories())}")
        print(f"🏪 Total toko: {len(product_db.get_all_shops())}")
        print("="*60 + "\n")
        
    except ImportError as e:
        print(f"❌ ERROR: Tidak bisa import product_data.py")
        print(f"📋 Detail error: {e}")
        print("\n⚠️  Pastikan file 'product_data.py' ada di folder yang sama!")
        print("="*60 + "\n")
        product_db = None
        
    except Exception as e:
        print(f"❌ ERROR saat memuat database: {e}")
        print(f"📋 Error type: {type(e).__name__}")
        import traceback
        print("\n📝 Traceback lengkap:")
        traceback.print_exc()
        print("\n⚠️  Chatbot akan berjalan TANPA fitur produk database.")
        print("="*60 + "\n")
        product_db = None

bot_name = "Sam"


# Context untuk menyimpan produk terakhir yang dibahas
last_discussed_product = None


def extract_product_name(msg):
    """Ekstrak nama produk dari pesan user"""
    # Kata-kata yang harus dihapus (bukan bagian dari nama produk)
    stopwords = ['harga', 'berapa', 'cek', 'lihat', 'ada', 'barang', 
                 'yang', 'ini', 'itu', 'dari', 'untuk', 'dengan',
                 'dong', 'ya', 'sih', 'nih', 'deh', 'nya', 'di', 'ke', 'dan',
                 'aku', 'saya', 'lagi', 'nyari', 'pengen', 'ingin',
                 'aja', 'saja', 'gimana', 'bagaimana', 'stok',
                 'kamu', 'jualan', 'jual', 'beli', 'mau', 'cari', 'produk',
                 'tersedia', 'tinggal', 'tersisa', 'masih', 'apa']
    
    # Jangan hapus kata 'warna' dan 'ukuran' dulu, akan dihapus terpisah
    words = msg.lower().split()
    
    # Hapus kata 'warna', 'ukuran', 'size' dan variannya
    color_size_words = ['warna', 'colour', 'color', 'ukuran', 'size', 'varian', 'pilihan']
    
    product_keywords = []
    for w in words:
        # Skip stopwords dan color/size words
        if w in stopwords or w in color_size_words:
            continue
        # Ambil kata yang panjangnya > 2 karakter
        if len(w) > 2:
            product_keywords.append(w)
    
    return ' '.join(product_keywords)


def extract_category(msg):
    """Ekstrak kategori dari pesan"""
    msg_lower = msg.lower()
    if product_db:
        categories = product_db.get_all_categories()
        for cat in categories:
            if cat and cat.lower() in msg_lower:
                return cat
    return None


def extract_shop_name(msg):
    """Ekstrak nama toko dari pesan"""
    msg_lower = msg.lower()
    if product_db:
        shops = product_db.get_all_shops()
        for shop in shops:
            if shop and shop.lower() in msg_lower:
                return shop
    return None


def extract_color(msg):
    """Ekstrak warna dari pesan"""
    msg_lower = msg.lower()
    # Daftar warna umum dalam bahasa Indonesia dan Inggris
    colors = ['merah', 'red', 'biru', 'blue', 'hijau', 'green', 'kuning', 'yellow',
              'hitam', 'black', 'putih', 'white', 'abu', 'gray', 'grey', 'pink',
              'ungu', 'purple', 'orange', 'oranye', 'coklat', 'brown', 'silver',
              'gold', 'emas', 'perak', 'navy', 'cream', 'krem', 'tosca']
    
    for color in colors:
        if color in msg_lower:
            return color
    return None


def extract_size(msg):
    """Ekstrak ukuran dari pesan"""
    msg_lower = msg.lower()
    # Pattern untuk size pakaian
    size_patterns = ['xs', 's', 'm', 'l', 'xl', 'xxl', 'xxxl']
    for size in size_patterns:
        if re.search(r'\b' + size + r'\b', msg_lower):
            return size.upper()
    
    # Pattern untuk size sepatu (angka)
    size_number = re.search(r'\b(3[5-9]|4[0-5])\b', msg_lower)
    if size_number:
        return size_number.group(0)
    
    return None


def is_asking_color(msg):
    """Cek apakah user menanyakan tentang warna"""
    color_keywords = ['warna', 'colour', 'color', 'varian warna', 'pilihan warna', 
                      'ada warna', 'warna apa', 'warnanya', 'tersisa warna', 
                      'warna tersedia', 'warna yang ada']
    msg_lower = msg.lower()
    
    # Cek apakah ada keyword warna DAN ada nama produk
    has_color_keyword = any(keyword in msg_lower for keyword in color_keywords)
    
    # Jika ada keyword warna, pastikan bukan hanya tanya kategori
    if has_color_keyword:
        # Ekstrak nama produk
        product_name = extract_product_name(msg)
        # Jika ada nama produk yang cukup spesifik (lebih dari 2 kata atau 5 karakter)
        if product_name and (len(product_name.split()) > 1 or len(product_name) > 5):
            return True
    
    return False


def is_asking_size(msg):
    """Cek apakah user menanyakan tentang ukuran"""
    size_keywords = ['ukuran', 'size', 'varian ukuran', 'pilihan ukuran',
                     'ada ukuran', 'ukuran apa', 'ukurannya', 'tersisa ukuran',
                     'ukuran tersedia', 'ukuran yang ada']
    msg_lower = msg.lower()
    
    # Cek apakah ada keyword ukuran DAN ada nama produk
    has_size_keyword = any(keyword in msg_lower for keyword in size_keywords)
    
    if has_size_keyword:
        # Ekstrak nama produk
        product_name = extract_product_name(msg)
        # Jika ada nama produk yang cukup spesifik
        if product_name and (len(product_name.split()) > 1 or len(product_name) > 5):
            return True
    
    return False


def handle_color_query(msg):
    """Handler khusus untuk pertanyaan tentang warna produk"""
    global last_discussed_product
    
    # Cek apakah ini pertanyaan follow-up (menggunakan kata 'yang', 'ada', dll tanpa nama produk)
    msg_lower = msg.lower()
    is_followup = any(word in msg_lower for word in ['yang warna', 'warna merah', 'warna hijau', 'warna biru', 
                                                       'warna hitam', 'warna putih', 'ada warna']) and \
                  not any(word in msg_lower for word in ['sepatu', 'tas', 'baju', 'celana', 'kaos', 'kemeja'])
    
    # Jika follow-up dan ada context sebelumnya
    if is_followup and last_discussed_product:
        product_name = last_discussed_product
    else:
        product_name = extract_product_name(msg)
    
    if product_name and len(product_name) > 2:
        # Cari produk
        results = product_db.search_product(product_name)
        
        if results:
            # Cek apakah user menanyakan warna spesifik
            specific_color = extract_color(msg)
            
            if specific_color:
                # Filter produk dengan warna spesifik
                color_matches = [p for p in results if specific_color.lower() in p.get('colour', '').lower()]
                
                if color_matches:
                    return f"""✅ {color_matches[0]['item_name']} warna {color_matches[0]['colour']} tersedia!

💰 Harga: Rp {color_matches[0]['price']:,.0f}
🏪 Toko: {color_matches[0]['shop_name']}"""
                else:
                    # Tampilkan warna yang tersedia
                    available_colors = set(p.get('colour', '') for p in results if p.get('colour'))
                    if available_colors:
                        colors_str = ', '.join(sorted(available_colors))
                        return f"❌ Maaf, warna {specific_color} tidak tersedia.\n\n🎨 Warna tersedia: {colors_str}"
                    else:
                        return f"❌ Maaf, warna {specific_color} tidak tersedia."
            
            # Jika tidak spesifik warna, tampilkan semua warna
            colors = set()
            products_by_color = {}
            
            for prod in results:
                if prod.get('colour'):
                    color = prod['colour']
                    colors.add(color)
                    if color not in products_by_color:
                        products_by_color[color] = []
                    products_by_color[color].append(prod)
            
            if colors:
                color_info = []
                for color in sorted(colors):
                    prods = products_by_color[color]
                    if len(prods) == 1:
                        color_info.append(f"• {color} - Rp {prods[0]['price']:,.0f}")
                    else:
                        color_info.append(f"• {color} - {len(prods)} varian")
                
                color_list = "\n".join(color_info)
                
                # Simpan context
                last_discussed_product = product_name
                product_found = results[0]['item_name']
                
                return f"""🎨 {product_found}:

{color_list}"""
            else:
                return f"Maaf, informasi warna untuk {product_name} tidak tersedia."
        else:
            return f"❌ Produk '{product_name}' tidak ditemukan."
    
    return "Silakan sebutkan nama produk yang ingin Anda cek warnanya."


def handle_size_query(msg):
    """Handler khusus untuk pertanyaan tentang ukuran produk"""
    product_name = extract_product_name(msg)
    
    if product_name and len(product_name) > 2:
        results = product_db.search_product(product_name)
        if results:
            return f"""📏 {results[0]['item_name']}:

🛍️ {len(results)} varian tersedia

💡 Untuk info ukuran detail, hubungi:
📱 WA: 0812-3456-7890"""
        else:
            return f"❌ Produk '{product_name}' tidak ditemukan."
    
    return "Silakan sebutkan nama produk yang ingin Anda cek ukurannya."


def handle_product_query(msg, tag):
    """Handler untuk query yang berhubungan dengan produk"""
    if not product_db:
        return """❌ Maaf, database produk sedang tidak tersedia.

🔧 Kemungkinan masalah:
• File 'data_produk.csv' tidak ditemukan
• Format CSV tidak sesuai
• Error saat loading database

💡 Saya masih bisa membantu dengan:
• Info pembayaran (ketik: "cara bayar")
• Info pengiriman (ketik: "ongkir")
• Cara order (ketik: "cara pesan")
• Kontak CS (ketik: "kontak")"""
    
    msg_lower = msg.lower()
    
    # PRIORITAS PERTAMA: Cek apakah user menanyakan WARNA
    if is_asking_color(msg):
        return handle_color_query(msg)
    
    # PRIORITAS KEDUA: Cek apakah user menanyakan UKURAN
    if is_asking_size(msg):
        return handle_size_query(msg)
    
    # Handle CEK PRODUK / CARI PRODUK
    if tag == "cek_produk":
        # Simpan context
        global last_discussed_product
        
        # Cek apakah ada nama toko spesifik
        shop_name = extract_shop_name(msg)
        if shop_name:
            products = product_db.get_products_by_shop(shop_name)
            if products:
                return f"🏪 Produk dari {shop_name}:\n\n" + product_db.format_product_list(products)
        
        # Cek apakah ada kategori spesifik
        category = extract_category(msg)
        if category:
            products = product_db.get_products_by_category(category)
            if products:
                return f"📦 Produk kategori {category}:\n\n" + product_db.format_product_list(products)
        
        # Cek apakah ada warna spesifik
        color = extract_color(msg)
        if color and product_db:
            products = product_db.df[product_db.df['colour'].str.lower().str.contains(color, na=False)]
            if not products.empty:
                return f"🎨 Produk dengan warna {color}:\n\n" + product_db.format_product_list(products.to_dict('records'))
        
        # Cek apakah ada nama produk spesifik
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            results = product_db.search_product(product_name)
            if results:
                last_discussed_product = product_name  # Simpan context
                return "🔍 Hasil pencarian:\n\n" + product_db.format_product_list(results)
        
        # Tampilkan kategori yang tersedia
        categories = product_db.get_all_categories()
        cat_list = "\n".join([f"• {cat}" for cat in categories[:10]])
        
        return f"""📦 Kategori produk kami:

{cat_list}
{'... dan lainnya' if len(categories) > 10 else ''}"""
    
    # Handle CEK HARGA
    elif tag == "cek_harga":
        # Ekstrak range harga jika ada
        price_range = product_db.extract_price_from_query(msg)
        if price_range:
            products = product_db.get_products_by_price_range(price_range[0], price_range[1])
            if products:
                return f"💰 Produk Rp {price_range[0]:,.0f} - Rp {price_range[1]:,.0f}:\n\n" + product_db.format_product_list(products)
            else:
                return f"❌ Tidak ada produk dengan harga Rp {price_range[0]:,.0f} - Rp {price_range[1]:,.0f}"
        
        # Cari produk spesifik
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            product = product_db.get_product_by_name(product_name)
            if product:
                return f"""💰 {product['item_name']}: Rp {product['price']:,.0f}
📝 {product['description']}
🏪 {product['shop_name']}"""
            else:
                results = product_db.search_product(product_name)
                if results:
                    return product_db.format_product_list(results)
        
        return "Silakan sebutkan nama produk yang ingin Anda cek harganya."
    
    # Handle CEK KATEGORI
    elif tag == "cek_kategori":
        categories = product_db.get_all_categories()
        cat_list = "\n".join([f"{i+1}. {cat}" for i, cat in enumerate(categories)])
        return f"""📦 Kategori produk ({len(categories)}):

{cat_list}"""
    
    # Handle CEK WARNA (dipanggil jika dari tag detection)
    elif tag == "cek_warna":
        return handle_color_query(msg)
    
    # Handle CEK UKURAN (dipanggil jika dari tag detection)
    elif tag == "cek_ukuran":
        return handle_size_query(msg)
    
    # Handle CEK STOK (sebenarnya cek ketersediaan produk di database)
    elif tag == "stok":
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            results = product_db.search_product(product_name)
            if results:
                # Jika hanya 1 produk, tampilkan detail
                if len(results) == 1:
                    product = results[0]
                    return f"""✅ {product['item_name']} tersedia!

💰 Rp {product['price']:,.0f}
🎨 {product['colour']}
🏪 {product['shop_name']}"""
                # Jika banyak, tampilkan list
                else:
                    return f"✅ {len(results)} varian tersedia:\n\n" + product_db.format_product_list(results)
            else:
                return f"❌ {product_name} tidak tersedia."
        return "Silakan sebutkan nama produk yang ingin Anda cek."
    
    # Handle TOKO
    elif tag == "toko":
        shops = product_db.get_all_shops()
        shop_list = "\n".join([f"{i+1}. {shop}" for i, shop in enumerate(shops[:15])])
        
        return f"""🏪 Toko/Seller ({len(shops)}):

{shop_list}
{'... dan lainnya' if len(shops) > 15 else ''}"""
    
    # Handle REKOMENDASI
    elif tag == "rekomendasi":
        all_products = product_db.df.to_dict('records')
        import random
        recommended = random.sample(all_products, min(5, len(all_products)))
        
        return f"""⭐ Rekomendasi Produk:

{product_db.format_product_list(recommended)}"""
    
    # Handle DESKRIPSI PRODUK
    elif tag == "deskripsi_produk":
        product_name = extract_product_name(msg)
        
        if product_name and len(product_name) > 2:
            product = product_db.get_product_by_name(product_name)
            if product:
                return f"""📦 {product['item_name']}

📝 {product['description']}
💰 Rp {product['price']:,.0f}
🎨 {product['colour']}
🏪 {product['shop_name']}"""
            else:
                results = product_db.search_product(product_name)
                if results:
                    return product_db.format_product_list(results)
        
        return "Silakan sebutkan nama produk yang ingin Anda ketahui detailnya."
    
    # Handle BANDINGKAN PRODUK
    elif tag == "bandingkan_produk":
        return "Silakan sebutkan 2 produk yang ingin dibandingkan."
    
    return None


def get_response(msg):
    """Main function untuk generate response"""
    sentence = tokenize(msg)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).to(device)

    output = model(X)
    _, predicted = torch.max(output, dim=1)

    tag = tags[predicted.item()]

    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]
    
    # Threshold confidence
    if prob.item() > 0.75:
        # Cek apakah tag berhubungan dengan produk
        product_tags = ['cek_produk', 'cek_harga', 'cek_kategori', 'stok', 'toko', 
                       'cek_warna', 'cek_ukuran', 'rekomendasi', 'deskripsi_produk', 
                       'bandingkan_produk']
        
        if tag in product_tags:
            response = handle_product_query(msg, tag)
            if response:
                return response
        
        # Response biasa dari intents
        for intent in intents['intents']:
            if tag == intent["tag"]:
                if intent['responses']:  # Hanya jika ada responses
                    return random.choice(intent['responses'])
    
    # Fallback: coba cari produk jika confidence rendah
    if product_db:
        # Coba cari berdasarkan keyword
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            results = product_db.search_product(product_name)
            if results:
                return "🔍 Mungkin Anda mencari produk ini?\n\n" + product_db.format_product_list(results, limit=3) + "\n\n💡 Atau ketik 'produk' untuk lihat katalog lengkap."
    
    # Ultimate fallback
    return """Maaf, saya kurang paham.

Saya bisa membantu:
• Cari produk
• Cek harga
• Lihat kategori
• Info pembayaran
• Info pengiriman
• Kontak CS"""


if __name__ == "__main__":
    print("=" * 60)
    print("🤖 CUSTOMER SERVICE CHATBOT - TOKO ONLINE")
    print("=" * 60)
    print("Selamat datang! Saya siap membantu Anda. 😊")
    print("Ketik 'quit' atau 'exit' untuk keluar")
    print("=" * 60)
    print()
    
    while True:
        try:
            sentence = input("Anda: ")
            if sentence.lower() in ['quit', 'exit', 'keluar']:
                print(f"\n{bot_name}: Terima kasih sudah berkunjung! Sampai jumpa! 👋\n")
                break

            resp = get_response(sentence)
            print(f"\n{bot_name}: {resp}\n")
            print("-" * 60)
        except KeyboardInterrupt:
            print(f"\n\n{bot_name}: Terima kasih sudah berkunjung! Sampai jumpa! 👋\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Silakan coba lagi.\n")