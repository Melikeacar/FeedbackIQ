# FeedbackIQ

FeedbackIQ, Türkçe müşteri yorumlarını analiz eden bir Streamlit uygulamasıdır. Şubelerin puanlarını ve şikâyet oranlarını karşılaştırabilir, sık tekrarlanan sorunları örnek yorumlarla inceleyebilir ve Gemini destekli asistana verileriniz hakkında sorular sorabilirsiniz.

## Kurulum

Proje klasöründe PowerShell açın. Aşağıdaki komutlar sanal ortamı hazırlar, bağımlılıkları yükler ve mevcut bir `.env` dosyası varsa onu korur.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Proje kökündeki `.env` dosyasına kendi Gemini API anahtarınızı girin. Son iki satır isteğe bağlıdır ve uygulamanın varsayılan modellerini gösterir.

```dotenv
GEMINI_API_KEY=anahtarinizi_buraya_yazin
GEMINI_MODEL=gemini-2.5-flash
GEMINI_AGENT_MODEL=gemini-2.5-flash
```

Uygulama, analiz başlarken Gemini istemcisini oluşturur. Tüm yorumlar yerel olarak etiketlenebilse bile API anahtarını önceden tanımlayın. Anahtarınızı paylaşmayın.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## İlk analiz

1. **Veri yükleme** sekmesinde otomatik yüklenen [örnek veriyi](data/starbucks_reviews_71.csv) inceleyin veya sol menüden kendi dosyanızı yükleyin.
2. Şube ve yorum sayılarını kontrol edip **Analizi başlat** düğmesine tıklayın. Sol menüden API isteklerini ve token kullanımını izleyebilirsiniz.
3. **Dashboard** sekmesinde şubeleri karşılaştırın. Şube filtresiyle duygu, kategori, puan ve şikâyet dağılımlarını inceleyin. En sık görülen üç sorunun örnek yorumlarını okuyun.
4. **Asistan** sekmesinde “Şikâyet oranı en yüksek şube hangisi?” veya “Servis hızıyla ilgili üç olumsuz yorum gösterir misin?” gibi sorular sorun.

## Veri biçimi

En fazla **100 yorum** içeren bir Excel (`.xlsx`) veya UTF-8 kodlu, virgülle ayrılmış CSV dosyası yükleyin. Başlamak için iki sütun yeterlidir.

```csv
branch,review
Kadıköy,"Kahve güzeldi, ancak siparişim çok geç hazırlandı."
Beşiktaş,"Çalışanlar çok ilgiliydi."
```

| Sütun | Zorunlu | Açıklama |
| --- | --- | --- |
| `branch` | Evet | Şube adı |
| `review` | Evet | Müşteri yorumu |
| `review_id` | Hayır | Benzersiz yorum kimliği. Eksikse uygulama üretir. |
| `rating` | Hayır | 1–5 arası puan. Yalnızca puan istatistiklerinde kullanılır. |

Uygulama 100 satır sınırını boş kayıtları elemeden önce kontrol eder. Şube adı veya yorum metni boş olan satırları atlar. Yinelenen yorum kimlikleri yüklemeyi durdurur.

### İsteğe bağlı etiketler

Önceden doğruladığınız etiketleri aşağıdaki sütunlarla ekleyebilirsiniz.

| Sütun | Kabul edilen değerler |
| --- | --- |
| `sentiment_hint` | `POS` (olumlu), `NEG` (olumsuz), `NEU` (nötr), `MIX` (karma) |
| `category_hint` | `PRODUCT`, `STAFF`, `SPEED`, `PRICE`, `HYGIENE`, `ATMOSPHERE`, `ORDER`, `OTHER` |
| `complaint_hint` | Şikâyet varsa `true`, `1`, `evet` veya `yes`. Yoksa `false`, `0`, `hayır` veya `no`. |

```csv
review_id,branch,review,rating,sentiment_hint,category_hint,complaint_hint
1,Kadıköy,"Sipariş çok geç hazırlandı.",2,NEG,SPEED,true
2,Beşiktaş,"Çalışanlar çok ilgiliydi.",5,POS,STAFF,false
```

## Analiz nasıl çalışır?

Uygulama önce eksik etiketleri Türkçe anahtar kelimelerle tamamlamaya çalışır. Hem olumlu hem olumsuz ifade bulursa duygu etiketini `MIX` olarak belirler. Kategori seçimi için tek bir kategorinin en fazla eşleşmeye sahip olması gerekir.

Üç etiketi de tamamlanan yorumlar yerel olarak işlenir. Kategori bulunamazsa veya en yüksek eşleşme sayısında birden fazla kategori varsa uygulama ilgili yorumları en fazla 25’lik gruplar hâlinde Gemini’ye gönderir.

Aynı oturumda son analiz edilen veri setini tekrar seçtiğinizde uygulama mevcut sonucu kullanır. Dashboard filtreleri yeni API isteği oluşturmaz.

**Veri gizliliği** açısından yüklemeden önce yorumlardaki kişisel bilgileri temizleyin. Sınıflandırma sırasında yorum metinleri, asistanı kullanırken de sorularınız ve ilgili araç sonuçları Gemini’ye iletilebilir.

## Geliştirme ve testler

| Dosya | Görevi |
| --- | --- |
| [app.py](app.py) | Streamlit arayüzü, oturum yönetimi ve Plotly grafikleri |
| [analysis.py](analysis.py) | Veri doğrulama, yerel etiketleme ve Gemini ile sınıflandırma |
| [tools.py](tools.py) | İstatistikler, şube karşılaştırmaları ve yorum filtreleri |
| [agent.py](agent.py) | Asistanın Gemini ile iletişimi ve araç çağrıları |

İstatistik, şikâyet sıralaması ve yorum filtreleme testlerini proje klasöründe çalıştırın.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

FeedbackIQ, Starbucks’ın resmî ürünü değildir. Örnek yorumları paylaşmadan veya yeniden kullanmadan önce gerekli izinleri kontrol edin.
