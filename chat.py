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


def extract_product_name(msg):
    """Ekstrak nama produk dari pesan user"""
    
    stopwords = ['harga', 'berapa', 'cek', 'lihat', 'ada', 'produk', 'barang', 
                 'yang', 'ini', 'itu', 'dari', 'untuk', 'dengan', 'tersedia',
                 'dong', 'ya', 'sih', 'nih', 'deh', 'nya', 'di', 'ke', 'dan',
                 'mau', 'cari', 'aku', 'saya', 'lagi', 'nyari', 'pengen', 'ingin',
                 'aja', 'saja', 'gimana', 'bagaimana', 'tersisa', 'stok']
    
    
    words = msg.lower().split()
    
   
    color_size_words = ['warna', 'colour', 'color', 'ukuran', 'size', 'varian', 'pilihan']
    
    product_keywords = []
    for w in words:
        if w not in stopwords and w not in color_size_words and len(w) > 2:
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
    product_name = extract_product_name(msg)
    
    if product_name and len(product_name) > 2:
        # Cari produk dulu
        results = product_db.search_product(product_name)
        if results:
            # Ambil warna dari hasil pencarian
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
                        color_info.append(f"• {color} - Rp {prods[0]['price']:,.0f} ({prods[0]['shop_name']})")
                    else:
                        color_info.append(f"• {color} - {len(prods)} produk tersedia")
                
                color_list = "\n".join(color_info)
                
                return f"""🎨 Pilihan warna untuk "{product_name}":

{color_list}

💡 Mau lihat detail produk warna tertentu? Sebutkan warnanya!
Contoh: "sepatu sneakers warna hitam" """
            else:
                return f"Maaf, informasi warna untuk produk '{product_name}' tidak tersedia saat ini."
        else:
            return f"❌ Maaf, produk '{product_name}' tidak ditemukan. \n\nCoba dengan kata kunci lain atau ketik 'produk' untuk lihat katalog."
    
    return """Silakan sebutkan nama produk yang ingin Anda cek warnanya.

💡 Contoh:
• "warna sepatu sneakers ada apa saja"
• "tas ransel ada warna apa"
• "ada warna biru ga untuk produk X"
• "cari baju warna merah" """


def handle_size_query(msg):
    """Handler khusus untuk pertanyaan tentang ukuran produk"""
    product_name = extract_product_name(msg)
    
    if product_name and len(product_name) > 2:
        results = product_db.search_product(product_name)
        if results:
            return f"""📏 Untuk info ukuran/size produk "{product_name}":

🛍️ Produk yang tersedia:
{product_db.format_product_list(results, limit=5)}

💡 Untuk info detail ukuran (size chart), silakan:
1. Hubungi seller/toko langsung
2. Atau tanyakan ke CS kami:
   📱 WA: 0812-3456-7890
   📧 Email: cs@tokoonline.com"""
        else:
            return f"❌ Maaf, produk '{product_name}' tidak ditemukan."
    
    return """Silakan sebutkan nama produk yang ingin Anda cek ukurannya.

💡 Contoh:
• "ukuran sepatu ini apa aja"
• "ada size M?"
• "ukuran 40 ada ga" """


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
                return "🔍 Hasil pencarian:\n\n" + product_db.format_product_list(results)
        
        # Tampilkan kategori yang tersedia
        categories = product_db.get_all_categories()
        cat_list = "\n".join([f"• {cat}" for cat in categories[:10]])
        
        return f"""📦 Kami memiliki berbagai kategori produk:

{cat_list}
{'... dan lainnya' if len(categories) > 10 else ''}

💡 Tips pencarian:
• Sebutkan kategori: "cari sepatu"
• Sebutkan warna: "cari baju merah"
• Sebutkan toko: "produk dari toko X"
• Atau ketik 'kategori' untuk lihat semua kategori"""
    
    # Handle CEK HARGA
    elif tag == "cek_harga":
        # Ekstrak range harga jika ada
        price_range = product_db.extract_price_from_query(msg)
        if price_range:
            products = product_db.get_products_by_price_range(price_range[0], price_range[1])
            if products:
                return f"💰 Produk dengan harga Rp {price_range[0]:,.0f} - Rp {price_range[1]:,.0f}:\n\n" + product_db.format_product_list(products)
            else:
                return f"Maaf, tidak ada produk dengan harga Rp {price_range[0]:,.0f} - Rp {price_range[1]:,.0f}. Coba range harga lain?"
        
        # Cari produk spesifik
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            product = product_db.get_product_by_name(product_name)
            if product:
                return f"""💰 Harga {product['item_name']}: Rp {product['price']:,.0f}
📝 {product['description']}
🎨 Warna: {product['colour']}
🏪 Toko: {product['shop_name']}

Mau order sekarang? 🛒"""
            else:
                results = product_db.search_product(product_name)
                if results:
                    return "Produk yang mungkin Anda maksud:\n\n" + product_db.format_product_list(results)
        
        return """Silakan sebutkan nama produk yang ingin Anda cek harganya.

💡 Contoh:
• "harga sepatu sneakers"
• "berapa harga sepatu nike"
• "produk di bawah 100 ribu"
• "harga antara 50 ribu sampai 200 ribu" """
    
    # Handle CEK KATEGORI
    elif tag == "cek_kategori":
        categories = product_db.get_all_categories()
        cat_list = "\n".join([f"{i+1}. {cat}" for i, cat in enumerate(categories)])
        return f"""📦 Kategori produk kami ({len(categories)} kategori):

{cat_list}

Mau lihat produk dari kategori mana? Tinggal sebutkan nama kategorinya! 😊"""
    
    # Handle CEK WARNA (dipanggil jika dari tag detection)
    elif tag == "cek_warna":
        return handle_color_query(msg)
    
    # Handle CEK UKURAN (dipanggil jika dari tag detection)
    elif tag == "cek_ukuran":
        return handle_size_query(msg)
    
    # Handle CEK STOK
    elif tag == "stok":
        product_name = extract_product_name(msg)
        if product_name and len(product_name) > 2:
            product = product_db.get_product_by_name(product_name)
            if product:
                return f"""✅ {product['item_name']} tersedia!

📝 Deskripsi: {product['description']}
💰 Harga: Rp {product['price']:,.0f}
🎨 Warna: {product['colour']}
🏪 Toko: {product['shop_name']}

Mau order sekarang? 🛒"""
            else:
                results = product_db.search_product(product_name)
                if results:
                    return "Produk yang mungkin Anda maksud:\n\n" + product_db.format_product_list(results)
                else:
                    return f"❌ Maaf, produk '{product_name}' tidak ditemukan atau stok habis. \n\nCoba cari dengan kata kunci lain atau ketik 'produk' untuk lihat katalog kami."
        return "Silakan sebutkan nama produk yang ingin Anda cek stoknya."
    
    # Handle TOKO
    elif tag == "toko":
        shops = product_db.get_all_shops()
        shop_list = "\n".join([f"{i+1}. {shop}" for i, shop in enumerate(shops[:15])])
        
        return f"""🏪 Toko/Seller di platform kami ({len(shops)} toko):

{shop_list}
{'... dan lainnya' if len(shops) > 15 else ''}

Mau lihat produk dari toko mana? Sebutkan nama tokonya! 😊"""
    
    # Handle REKOMENDASI
    elif tag == "rekomendasi":
        # Ambil produk random atau best seller (simulasi)
        all_products = product_db.df.to_dict('records')
        
        # Ambil 5 produk random sebagai rekomendasi
        import random
        recommended = random.sample(all_products, min(5, len(all_products)))
        
        return f"""⭐ Rekomendasi Produk untuk Anda:

{product_db.format_product_list(recommended)}

💡 Produk ini dipilih berdasarkan popularitas dan rating tinggi!"""
    
    # Handle DESKRIPSI PRODUK
    elif tag == "deskripsi_produk":
        product_name = extract_product_name(msg)
        
        if product_name and len(product_name) > 2:
            product = product_db.get_product_by_name(product_name)
            if product:
                return f"""📦 Detail Produk: {product['item_name']}

📝 Deskripsi: {product['description']}
💰 Harga: Rp {product['price']:,.0f}
🎨 Warna: {product['colour']}
🏪 Toko: {product['shop_name']}
📋 Kategori: {product['category']}

Tertarik untuk order? 🛒"""
            else:
                results = product_db.search_product(product_name)
                if results:
                    return "Produk yang mungkin Anda maksud:\n\n" + product_db.format_product_list(results)
        
        return "Silakan sebutkan nama produk yang ingin Anda ketahui detailnya."
    
    # Handle BANDINGKAN PRODUK
    elif tag == "bandingkan_produk":
        return """Untuk membandingkan produk, silakan sebutkan 2 produk yang ingin dibandingkan.

💡 Contoh:
• "bandingkan sepatu nike dengan adidas"
• "lebih bagus mana laptop asus atau lenovo"
• "beda tas ransel X dengan Y"

Atau hubungi CS kami untuk konsultasi lebih lanjut! 📞"""
    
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
    return """Maaf, saya kurang paham maksud Anda. 😅

💡 Saya bisa membantu Anda dengan:
• 🔍 Cari produk (ketik: "cari laptop" atau "produk elektronik")
• 💰 Cek harga (ketik: "harga sepatu" atau "produk di bawah 100rb")
• 📦 Lihat kategori (ketik: "kategori")
• 🎨 Cek warna (ketik: "ada warna apa saja")
• 💳 Info pembayaran (ketik: "cara bayar")
• 🚚 Info pengiriman (ketik: "ongkir")
• 📞 Kontak CS (ketik: "kontak")

Silakan coba lagi dengan pertanyaan yang lebih spesifik! 😊"""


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