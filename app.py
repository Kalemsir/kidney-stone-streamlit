import streamlit as st
import cv2
import numpy as np
from tensorflow import keras
from PIL import Image
import time
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="Böbrek Taşı Tespit Sistemi",
    page_icon="🩺",
    layout="wide"
)

# CSS ile stil
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .stone-detected {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .normal {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Model yükleme (cache)
@st.cache_resource
def load_model():
    return keras.models.load_model('kidney_stone_final.keras')

# Taş bölgesini işaretleme + boyut tahmini
def draw_stone_overlay(image, pixel_spacing=0.15):
    """
    Taş bölgesini görüntüde işaretler ve tahmini boyut (mm) döndürür.
    image: RGB (H,W,3), 0-255
    """
    img = image.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Biraz daha yumuşak threshold
    _, thresh = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, 0.0

    largest = max(contours, key=cv2.contourArea)
    area_pixels = cv2.contourArea(largest)
    if area_pixels < 20:      # çok küçük gürültüleri at
        return img, 0.0

    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    x, y, w, h = cv2.boundingRect(largest)

    cx, cy, radius = int(cx), int(cy), int(radius)
    x, y, w, h = int(x), int(y), int(w), int(h)

    # Kırmızı daire
    cv2.circle(img, (cx, cy), radius, (255, 0, 0), 2)
    # Sarı dikdörtgen
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 0), 2)

    diameter_pixels = radius * 2
    diameter_mm = round(diameter_pixels * pixel_spacing, 1)

    # Üstüne yazı
    cv2.putText(
        img,
        f"~{diameter_mm} mm",
        (x, max(0, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2,
        cv2.LINE_AA
    )

    return img, diameter_mm

# 1 haftalık diyet menüsü
def get_weekly_diet_menu(size_mm):
    if size_mm == 0 or size_mm is None:
        return {
            "title": "🟢 KORUYUCU DİYET PROGRAMI (7 Gün)",
            "water": "2-3 litre/gün",
            "menu": {
                "Pazartesi": {
                    "Sabah": "Yulaf lapası + 1 bardak su, Meyve (elma/armut)",
                    "Öğle": "Izgara tavuk + Salata + Pirinç pilavı, Ayran",
                    "Akşam": "Balık + Haşlanmış sebze + Yoğurt",
                    "Ara": "Limonata (2 bardak), Çiğ badem (az)"
                },
                "Salı": {
                    "Sabah": "Peynir + Domates + Zeytin (az) + 1 bardak su",
                    "Öğle": "Sebze yemeği + Bulgur pilavı + Cacık",
                    "Akşam": "Tavuk sote + Salata + Yoğurt",
                    "Ara": "Meyve suyu (taze sıkılmış), Portakal"
                },
                "Çarşamba": {
                    "Sabah": "Omlet + Tam buğday ekmeği + Su",
                    "Öğle": "Kuru fasulye + Pirinç + Salata",
                    "Akşam": "Izgara balık + Fırınlanmış patates + Yeşillik",
                    "Ara": "Limonata, Elma"
                },
                "Perşembe": {
                    "Sabah": "Yoğurt + Bal + Meyve + Su",
                    "Öğle": "Mercimek çorbası + Makarna + Salata",
                    "Akşam": "Hindi sote + Sebze + Ayran",
                    "Ara": "Taze meyve, Havuç suyu"
                },
                "Cuma": {
                    "Sabah": "Peynir + Yumurta + Domates + Su",
                    "Öğle": "Izgara köfte + Patates + Salata",
                    "Akşam": "Tavuk çorbası + Sebze yemeği + Yoğurt",
                    "Ara": "Limonata, Muz"
                },
                "Cumartesi": {
                    "Sabah": "Menemen + Tam buğday ekmeği + Su",
                    "Öğle": "Zeytinyağlı sebze + Pilav + Cacık",
                    "Akşam": "Balık + Salata + Yoğurt",
                    "Ara": "Portakal suyu, Karpuz"
                },
                "Pazar": {
                    "Sabah": "Yulaf + Süt + Meyve + Su",
                    "Öğle": "Tavuk + Makarna + Salata",
                    "Akşam": "Sebze çorbası + Omlet + Yoğurt",
                    "Ara": "Limonata, Elma"
                }
            }
        }
    elif size_mm < 3:
        return {
            "title": "🟡 KÜÇÜK TAŞ DİYET PROGRAMI (7 Gün)",
            "water": "3-4 litre/gün (MÜTHİŞ ÖNEMLİ!)",
            "menu": {
                "Pazartesi": {
                    "Sabah": "Yulaf + Az yağlı süt + Su (2 bardak), Limonata",
                    "Öğle": "Izgara tavuk (100g) + Bol salata + Pirinç (az), Su (2 bardak)",
                    "Akşam": "Balık + Haşlanmış sebze + Yoğurt (az tuzlu)",
                    "Ara": "Limonata (3 bardak), Meyve (elma, armut)"
                },
                "Salı": {
                    "Sabah": "Beyaz peynir (az) + Domates + Salatalık, Su (2 bardak)",
                    "Öğle": "Sebze yemeği + Bulgur (az) + Cacık, Su (2 bardak)",
                    "Akşam": "Hindi sote + Yeşil salata + Yoğurt",
                    "Ara": "Portakal suyu (taze), Limonata (2 bardak)"
                },
                "Çarşamba": {
                    "Sabah": "Omlet (az yağ) + Tam buğday ekmeği (1 dilim), Su (2 bardak)",
                    "Öğle": "Mercimek çorbası (tuzsuz) + Salata + Limonata",
                    "Akşam": "Izgara balık + Sebze + Ayran (az tuzlu)",
                    "Ara": "Limonata (3 bardak), Muz"
                },
                "Perşembe": {
                    "Sabah": "Yoğurt + Bal + Meyve, Su (2 bardak)",
                    "Öğle": "Tavuk haşlama + Pirinç pilavı + Salata, Su (2 bardak)",
                    "Akşam": "Sebze yemeği + Yoğurt + Yeşillik",
                    "Ara": "Limonata (4 bardak!), Elma"
                },
                "Cuma": {
                    "Sabah": "Peynir + Yumurta + Domates, Su (2 bardak)",
                    "Öğle": "Köfte (az yağ) + Salata + Bulgur, Limonata",
                    "Akşam": "Balık çorbası + Sebze + Yoğurt",
                    "Ara": "Portakal suyu, Su (2 bardak)"
                },
                "Cumartesi": {
                    "Sabah": "Menemen (az tuz) + Ekmeği Su (2 bardak)",
                    "Öğle": "Zeytinyağlı enginar + Pilav + Cacık, Limonata",
                    "Akşam": "Izgara tavuk + Salata + Yoğurt",
                    "Ara": "Limonata (3 bardak), Kavun"
                },
                "Pazar": {
                    "Sabah": "Yulaf + Süt + Meyve, Su (2 bardak)",
                    "Öğle": "Tavuk sote + Makarna + Salata, Su (2 bardak)",
                    "Akşam": "Sebze çorbası + Omlet + Yoğurt",
                    "Ara": "Limonata (4 bardak), Elma"
                }
            }
        }
    else:
        return {
            "title": "🔴 ORTA-BÜYÜK TAŞ DİYET PROGRAMI (7 Gün)",
            "water": "4-5 litre/gün (ÇOK ÇOK ÖNEMLİ!!!)",
            "menu": {
                "Pazartesi": {
                    "Sabah": "Yulaf + Az yağlı süt, Su (3 bardak), Limonata (2 bardak)",
                    "Öğle": "Haşlanmış tavuk (50g) + Bol salata, Su (3 bardak)",
                    "Akşam": "Balık (haşlama) + Sebze + Yoğurt (tuzsuz)",
                    "Ara": "Limonata (5 bardak!), Portakal"
                },
                "Salı": {
                    "Sabah": "Beyaz peynir (çok az) + Salatalık, Su (3 bardak)",
                    "Öğle": "Sebze yemeği + Pirinç (çok az), Limonata (2 bardak)",
                    "Akşam": "Tavuk haşlama + Yeşil salata",
                    "Ara": "Su (4 bardak), Limonata (3 bardak)"
                },
                "Çarşamba": {
                    "Sabah": "Omlet (tuzsuz) + Su (3 bardak)",
                    "Öğle": "Sebze çorbası (tuzsuz) + Salata, Limonata (2 bardak)",
                    "Akşam": "Balık + Haşlanmış sebze",
                    "Ara": "Limonata (5 bardak), Meyve"
                },
                "Perşembe": {
                    "Sabah": "Yoğurt (tuzsuz) + Meyve, Su (3 bardak)",
                    "Öğle": "Tavuk (az) + Salata + Limonata (2 bardak)",
                    "Akşam": "Sebze yemeği + Yoğurt",
                    "Ara": "Su (5 bardak!), Portakal"
                },
                "Cuma": {
                    "Sabah": "Yumurta + Domates, Su (3 bardak)",
                    "Öğle": "Balık + Salata + Limonata (2 bardak)",
                    "Akşam": "Sebze çorbası + Yeşillik",
                    "Ara": "Limonata (6 bardak!)"
                },
                "Cumartesi": {
                    "Sabah": "Menemen (tuzsuz), Su (3 bardak)",
                    "Öğle": "Zeytinyağlı sebze + Salata, Limonata",
                    "Akşam": "Tavuk + Sebze + Yoğurt",
                    "Ara": "Su (4 bardak), Limonata (3 bardak)"
                },
                "Pazar": {
                    "Sabah": "Yulaf + Süt, Su (3 bardak)",
                    "Öğle": "Sebze yemeği + Salata, Limonata (2 bardak)",
                    "Akşam": "Balık + Yeşillik + Yoğurt",
                    "Ara": "Limonata (5 bardak!), Meyve"
                }
            }
        }

# Bilimsel öneriler
def get_medical_recommendations(size_mm):
    if size_mm == 0 or size_mm is None:
        return [
            "✅ Düzenli egzersiz yapın (günde 30 dakika yürüyüş)",
            "✅ Stres yönetimi (yoga, meditasyon)",
            "✅ Yılda 1 kez kontrole gidin",
            "✅ Ailede böbrek taşı varsa dikkat edin"
        ]
    elif size_mm < 3:
        return [
            "💧 SU İÇMEYİ UNUTMAYIN! (Her saat 1 bardak)",
            "🚶 Günde 2-3 kez 20 dakika yürüyün (taşın düşmesine yardımcı)",
            "🛏️ Ağrı varsa dinlenin, zorlamayın",
            "🔥 Ağrılı bölgeye sıcak su torbası uygulayın (15-20 dakika)",
            "📊 2-4 hafta sonra kontrol ultrason çektirin",
            "⚠️ Şiddetli ağrı, kan, ateş varsa ACİL servise gidin",
            "🧘 Stres taşı büyütebilir, sakin kalın"
        ]
    else:
        return [
            "🏥 HEMEN üroloji randevusu alın (bu hafta içinde!)",
            "💧 SU ÇOK ÖNEMLİ! Her saat su için, 4-5 litre/gün",
            "🚶 Hafif yürüyüş (ağrı yoksa), taşın ilerlemesine yardımcı",
            "🔥 Ağrı kesici olarak: Sıcak su torbası (20 dakika)",
            "💊 Doktorunuz alfa bloker ilaç yazabilir (tamsulosin)",
            "🛏️ Çok dinlenin, ağır kaldırmayın",
            "⚠️ ŞİDDETLİ AĞRI, KAN, ATEŞ → ACİL SERVİS!",
            "📊 1-2 hafta içinde kontrol muayenesi şart",
            "🏥 Litotripsi (ESWL) veya URS gerekebilir",
            "🧘 Sakin kalın, panik taşı büyütür"
        ]

def main():
    st.markdown('<h1 class="main-header">🩺 Böbrek Taşı Tespit Sistemi</h1>', unsafe_allow_html=True)

    st.markdown("""
    <div style='background-color: #e3f2fd; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h3 style='color: #1976d2;'>📋 Kullanım Talimatları:</h3>
        <ul>
            <li>✅ <b>Desteklenen formatlar:</b> JPG, JPEG, PNG</li>
            <li>✅ <b>Önerilen:</b> Böbrek ultrason veya CT görüntüsü</li>
            <li>✅ <b>Analiz süresi:</b> 2-3 saniye</li>
            <li>⚠️ <b>Önemli:</b> Bu sistem yalnızca yardımcı bir araçtır. Kesin tanı için mutlaka doktora başvurun!</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📸 Böbrek görüntüsünü yükleyin",
        type=['jpg', 'jpeg', 'png'],
        help="JPG, JPEG veya PNG formatında görüntü yükleyin"
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📷 Yüklenen Görüntü")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True)

        if st.button("🔍 ANALİZ BAŞLAT", use_container_width=True):
            with st.spinner('Analiz ediliyor... Lütfen bekleyin...'):
                model = load_model()

                img = np.array(image.convert("RGB"))
                img_resized = cv2.resize(img, (224, 224))
                img_normalized = img_resized / 255.0
                img_input = np.expand_dims(img_normalized, axis=0)

                pred_prob = model.predict(img_input, verbose=0)[0][0]

                progress_bar = st.progress(0)
                for percent in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(percent + 1)
                time.sleep(0.5)

            st.success("✅ Analiz tamamlandı!")

            # Varsayılanlar
            category = "—"
            severity = "—"
            size_mm = 0.0
            confidence = 0.0
            overlay_img = None

            with col2:
                if pred_prob > 0.5:
                    confidence = pred_prob * 100
                    overlay_img, size_mm = draw_stone_overlay(img_resized, 0.15)

                    st.markdown(f"""
                    <div class="result-box stone-detected">
                        <h2 style='color: #d32f2f;'>🔴 BÖBREK TAŞI TESPİT EDİLDİ</h2>
                        <h3>Güven: %{confidence:.1f}</h3>
                        <h3>📏 Tahmini Boyut: ~{size_mm} mm</h3>
                    </div>
                    """, unsafe_allow_html=True)

                    if size_mm < 3:
                        category = "🟡 Küçük Taş (0-3mm)"
                        severity = "Hafif - Kendiliğinden düşebilir"
                    elif size_mm < 5:
                        category = "🟠 Orta-Küçük Taş (3-5mm)"
                        severity = "Orta - İlaç + Diyet gerekli"
                    elif size_mm < 7:
                        category = "🟠 Orta Taş (5-7mm)"
                        severity = "Orta-Yüksek - Medikal müdahale"
                    else:
                        category = "🔴 Büyük Taş (≥7mm)"
                        severity = "Yüksek - ACİL doktor!"

                    st.info(f"**Kategori:** {category}\n\n**Önem:** {severity}")

                    if overlay_img is not None:
                        st.subheader("🔍 İşaretlenmiş Görüntü")
                        st.image(overlay_img, caption="Taş bölgesi işaretlendi", use_column_width=True)

                else:
                    confidence = (1 - pred_prob) * 100
                    size_mm = 0.0

                    st.markdown(f"""
                    <div class="result-box normal">
                        <h2 style='color: #388e3c;'>🟢 NORMAL - TAŞ TESPİT EDİLMEDİ</h2>
                        <h3>Güven: %{confidence:.1f}</h3>
                    </div>
                    """, unsafe_allow_html=True)

            # Diyet
            st.markdown("---")
            st.header("🥗 1 HAFTALIK DİYET PROGRAMI")

            diet_menu = get_weekly_diet_menu(size_mm)
            st.subheader(diet_menu['title'])
            st.markdown(f"**💧 Günlük Su Tüketimi: {diet_menu['water']}**")

            for day, meals in diet_menu['menu'].items():
                with st.expander(f"📅 {day}"):
                    st.markdown(f"**🌅 Sabah:** {meals['Sabah']}")
                    st.markdown(f"**☀️ Öğle:** {meals['Öğle']}")
                    st.markdown(f"**🌙 Akşam:** {meals['Akşam']}")
                    st.markdown(f"**🍎 Ara Öğün:** {meals['Ara']}")

            # Bilimsel öneriler
            st.markdown("---")
            st.header("💡 BİLİMSEL ÖNERİLER & TAKİP PLANI")

            recommendations = get_medical_recommendations(size_mm)
            for rec in recommendations:
                st.markdown(f"- {rec}")

            # Sonuçları session_state'e kaydet
            st.session_state["last_size_mm"] = float(size_mm)
            st.session_state["last_confidence"] = float(confidence)
            st.session_state["last_category"] = category
            st.session_state["last_severity"] = severity
            st.session_state["last_diet_menu"] = diet_menu

    # PDF RAPOR
    st.markdown("---")
    st.header("📄 Rapor İndir")

    if "last_confidence" in st.session_state:
        if st.button("📥 PDF Raporu Oluştur"):
            size_mm = st.session_state["last_size_mm"]
            confidence = st.session_state["last_confidence"]
            category = st.session_state["last_category"]
            severity = st.session_state["last_severity"]
            diet_menu = st.session_state["last_diet_menu"]

            buffer = BytesIO()
            c = canvas.Canvas(buffer, pagesize=A4)
            width, height = A4

            c.setFont("Helvetica-Bold", 16)
            c.drawString(50, height - 50, "Böbrek Taşı Tespit Raporu")

            c.setFont("Helvetica", 11)
            y = height - 90
            sonuc_text = "BÖBREK TAŞI TESPİT EDİLDİ" if size_mm > 0 else "NORMAL - Taş tespit edilmedi"
            c.drawString(50, y, f"Sonuç: {sonuc_text}")
            y -= 20
            c.drawString(50, y, f"Güven: %{confidence:.1f}")
            y -= 20
            if size_mm > 0:
                c.drawString(50, y, f"Tahmini Boyut: ~{size_mm} mm")
                y -= 20
                c.drawString(50, y, f"Kategori: {category}")
                y -= 20
                c.drawString(50, y, f"Önem: {severity}")
                y -= 30

            c.drawString(50, y, f"Günlük Su Önerisi: {diet_menu['water']}")
            y -= 30

            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y, "Genel Öneriler:")
            y -= 20
            c.setFont("Helvetica", 10)

            recs = get_medical_recommendations(size_mm)
            for rec in recs:
                if y < 80:
                    c.showPage()
                    y = height - 50
                    c.setFont("Helvetica", 10)
                c.drawString(60, y, f"- {rec}")
                y -= 15

            c.showPage()
            c.save()
            buffer.seek(0)

            st.download_button(
                label="📥 PDF Raporu Kaydet",
                data=buffer,
                file_name="kidney_stone_report.pdf",
                mime="application/pdf"
            )
    else:
        st.info("Önce bir görüntü yükleyip analiz edin, sonra PDF raporu oluşturabilirsiniz.")

    # Uyarı
    st.markdown("---")
    st.warning("""
    ⚠️ **ÖNEMLİ UYARI:**

    Bu sistem yalnızca **yardımcı bir tarama aracıdır**. 
    Kesin tanı ve tedavi için **mutlaka bir üroloji uzmanına** başvurun.

    📞 Acil durumlar: Şiddetli ağrı, yüksek ateş, idrarda kan → **ACİL SERVİS**
    """)

if __name__ == "__main__":
    main()
