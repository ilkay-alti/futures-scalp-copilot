# Futures Scalp Copilot (`CryptoMarketAnalist`)

Binance USDT-M Sürekli Vadeli İşlemler (Perpetual Futures) piyasası için geliştirilmiş; çoklu zaman dilimi (MTF) teknik analiz, türev veri skorlaması, volatilite tabanlı risk/kaldıraç planlama, zero-lookahead geriye dönük test (backtest), SQLite canlı sinyal takibi ve **Türkçe Telegram botu** içeren modüler scalp analiz sistemidir.

---

## Temel Özellikler

- **3 Aşamalı Asenkron Tarayıcı:**
  1. **Aşama 1 (Toplu Keşif):** 3 REST çağrısı ile aktif USDT-M paritelerini (stabil coin bazlı çiftler hariç) 24s hacme göre sıralar, ilk 30 paritenin anlık fonlama oranı (funding rate) ve bid/ask makası (spread) bilgisini alır.
  2. **Aşama 2 (MTF Mum Analizi):** `asyncio.Semaphore(8)` ve 30 sn TTL önbelleği ile 5d, 15d ve 1s verilerini çeker. Repainting önlemek için tüm indikatörler yalnızca **kapanmış mumlar** (`iloc[:-1]`) üzerinden hesaplanır.
  3. **Aşama 3 (Türev Zenginleştirme):** Kısa listeye giren adaylar için 15d/1s Açık Pozisyon (OI) değişimi ve ilk 20 kademe emir defteri dengesizliğini (orderbook imbalance) hesaplayarak 0–100 arası güven skoru üretir.
- **BTC Rejim ve Şok Filtresi:** Her taramada önce `BTC/USDT:USDT` (`5m`/`15m`) incelenir. BTC'de `> 1.5x ATR` sert düşüş şoku varken altcoin LONG, sert yükseliş şoku varken altcoin SHORT sinyalleri otomatik engellenir.
- **Zero-Lookahead Backtester:** 15d ve 1s mumları kapanış zaman damgalarıyla (`close_ts <= 5m_close_ts`) hizalanır; komisyon + kayma düşülerek H1 (ilk yarı) ve H2 (out-of-sample ikinci yarı) dönem tutarlılığı raporlanır.
- **Canlı Sinyal Takipçisi & Grafikler:** Telegram üzerinden takibe alınan sinyaller 60 sn'de bir kontrol edilir; TP1, TP2, TP3 ve Stop gerçekleşmeleri otomatik bildirilir. Karanlık tema candlestick grafikleri sağ eksende SL/Giriş/TP etiketleriyle üretilir.

---

## Mimari ve Klasör Yapısı

```text
CryptoMarketAnalist/
├── pyproject.toml                  # Proje ve pytest yapılandırması
├── .env.example                    # Örnek ortam değişkenleri
├── src/
│   ├── config.py                   # Pydantic tabanlı yapılandırma (Settings)
│   ├── main.py                     # CLI (--scan-once, --backtest) ve Telegram bot giriş noktası
│   ├── exchange/
│   │   └── binance_client.py       # Asenkron CCXT Binance USDT-M istemcisi ve sayfalama
│   ├── analysis/
│   │   ├── indicators.py           # EMA, Wilder RSI/ATR/ADX, UTC Session VWAP, BB-Z, Donchian
│   │   ├── scorer.py               # BTC şok filtresi, Kurulum A/B/C ve 0-100 puanlama
│   │   └── scanner.py              # 3 aşamalı evren tarayıcı ve tek parite tanılama
│   ├── risk/
│   │   └── planner.py              # ATR stop, kademeli TP1-TP3, net R:R ve güvenli kaldıraç hesabı
│   ├── backtest/
│   │   └── runner.py               # Vektörel ön filtreli zero-lookahead backtest motoru
│   ├── storage/
│   │   └── journal.py              # SQLite sinyal günlüğü ve idempotent TP/SL durum takibi
│   └── bot/
│       ├── chart.py                # mplfinance tabanlı 5d/15d sinyal grafiği oluşturucu
│       └── telegram_app.py         # Türkçe Telegram komutları, satır içi butonlar ve takip döngüsü
└── tests/
    ├── test_analysis_and_risk.py   # Kurulum A/B/C, veto, risk planı ve grafik testleri
    └── test_backtest_and_journal.py# İdempotent günlük ve zero-lookahead backtest testleri
```

---

## Strateji Kurulumları ve Filtreler

### Kurulum A — Güçlü Trend Geri Çekilmesi (`TREND_PULLBACK`, 5d)
- **Trend Uyumu:** 1s (`close > ema50 > ema200`) ve 15d (`close > ema20 > ema50 > ema200`, `ADX >= 22`) aynı yönde hizalı (SHORT için simetrik tersi).
- **Tetikleyici:** 5d mum fitili EMA20 bölgesine dokunup yönlü gövdeyle EMA20 ve VWAP üstünde (SHORT için altında) kapanır; RSI `42–62` (`38–58` SHORT), hacim `>= 1.2x` ortalama.

### Kurulum B — Aşırı Uzama Dönüşü (`EXTREME_REVERSAL`, 15d — Varsayılan Kapalı)
- **Durum:** `ENABLE_SETUP_B_REVERSAL=false` (30 günlük stres testinde tüm haftalarda eksi yazdığı için varsayılan olarak kapalıdır; `.env` üzerinden açılabilir).
- **Rejim Şartı:** `1s ADX <= 32` (kontrolsüz tek yönlü trend dışındaki ortalamaya dönüş fırsatları).
- **Tetikleyici:** Bir önceki 15d mumda `|BB-Z| >= 2.2` ve RSI uç bölgesi (`<= 28` LONG / `>= 72` SHORT) sonrası mevcut 15d mumda VWAP'tan `>= 1.5x ATR` sapma ile ters yönde kapanış ve `>= 1.4x` hacim.

### Kurulum C — Momentum Kırılımı (`MOMENTUM_BREAKOUT`, 5d)
- **Trend Şartı:** 1s (`close > ema50 > ema200`) ve 15d (`close > ema50 > ema200`, `ADX >= 20`) tam yönlü hizalanma.
- **Tetikleyici:** 5d kapanışın önceki 20 barlık Donchian kanalını kırması, hacmin `>= 1.5x` olması ve RSI'ın `55–75` (LONG) / `25–45` (SHORT) bandında kalması.

### Zorunlu Veto Kapıları & Puanlama (0–100)
- **BTC 1s Makro Trend & 15d Veto:** `REQUIRE_BTC_1H_TREND=true` ile trend kurulumlarında `LONG` için BTC 1s makro yükseliş, `SHORT` için BTC 1s makro düşüş şartı aranır; ters BTC 15d eğiliminde altcoin sinyali engellenir.
- **VWAP Sıfırlama & Seans Filtresi:** `00:00–01:59 UTC` (VWAP günlük reset) kapalıdır (`BLOCK_VWAP_RESET_HOURS=true`); varsayılan yüksek likidite penceresi `07:00–16:59 UTC` (`TR 10:00–19:59`, `ENABLE_SESSION_FILTER=true`) olarak uygulanır.
- **Makas (Spread) Limiti:** `spread <= %0.05` (`MAX_SPREAD_PCT`).
- **Fonlama Oranı Vetosu:** LONG için `funding > +%0.05`, SHORT için `funding < -%0.05` engellenir.
- **Yönlü Giriş Kayması (Drift):** Lehe geri çekilmelere izin verilir; sinyal yönünde `> 0.55x ATR` kaçan veya stop yönüne `> 0.85x ATR` kayan işlemler elenir.
- **Puan Dağılımı:** Kurulum & MTF Yapısı (`45`) + Momentum/Hacim (`20`) + Türev Veri (`20`: OI 15d değişimi, L2 emir defteri dengesi, nötr fonlama) + BTC Uyumu (`15`).

---

## Risk, Çıkış ve Kaldıraç Matematiği

- **Stop Loss Mesafesi:**
  - `TREND_PULLBACK` ve `MOMENTUM_BREAKOUT` (5d): `2.0 × ATR_5m`
  - `EXTREME_REVERSAL` (15d): `1.8 × ATR_15m`
  - Stop yüzdesi `%0.65 – %3.50` aralığında ve gidiş-dönüş maliyetinin (`2 × taker_fee + slippage`) stoba oranı `<= %30` olmalıdır.
- **Kademeli Kâr Al ve İzleyen Stop:**
  - **5d Kurulumlar:** `TP1 = 1.2R`, `TP2 = 2.0R`, `TP3 = 3.0R`
  - **15d Kurulum:** `TP1 = 1.0R`, `TP2 = 1.5R`, `TP3 = 2.2R`
  - **Çıkış Planı:** **%40 TP1** (stop `-0.35R` seviyesine çekilir) → **%40 TP2** (stop komisyon dahil başabaş `BE` seviyesine çekilir) → **%20 TP3**.
- **Güvenli İzole Kaldıraç:** `min(MAX_LEVERAGE, floor(1 / (sl_pct × 2.2)))` formülü ile likidasyon mesafesi stopun en az `~2.2` katı uzağında tutulur. Tek işlem teminatı kasanın `%50`'sini aşarsa pozisyon otomatik ölçeklenir.

---

## Kurulum ve Yapılandırma

**Gereksinimler:** Python `3.11+`

```bash
git clone https://github.com/ilkay-alti/futures-scalp-copilot.git
cd futures-scalp-copilot
pip3 install -e .
# veya doğrudan bağımlılıklar:
pip3 install ccxt python-telegram-bot pydantic-settings mplfinance pytest
```

Ortam dosyasını oluşturun:

```bash
cp .env.example .env
```

`.env` değişkenleri:

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `TELEGRAM_BOT_TOKEN` | `""` | `@BotFather` üzerinden alınan Telegram bot token'ı |
| `TELEGRAM_ALLOWED_USER_IDS` | `""` | Virgülle ayrılmış izinli Telegram kullanıcı ID'leri (boşsa herkese açık) |
| `TOP_N_PAIRS` | `30` | `/scan` ile taranacak en hacimli USDT-M parite sayısı |
| `ACCOUNT_EQUITY_USDT` | `1000.0` | Pozisyon boyutu hesabı için toplam kasa (USDT) |
| `RISK_PER_TRADE_PCT` | `1.0` | İşlem başı maksimum risk yüzdesi (%) |
| `MAX_LEVERAGE` | `20` | Önerilecek maksimum izole kaldıraç tavanı |
| `TAKER_FEE_PCT` | `0.0005` | Tek yön piyasa emri komisyonu (`0.0005` = `%0.05`) |
| `SLIPPAGE_PCT` | `0.0003` | Tahmini gidiş-dönüş kayma payı (`%0.03`) |
| `MIN_SL_PCT` / `MAX_SL_PCT` | `0.0065` / `0.035` | İzin verilen minimum ve maksimum stop mesafesi oranı |
| `MIN_NET_RR_TP2` | `1.25` | Komisyon sonrası TP2 için minimum net R:R eşiği |
| `MAX_FEE_TO_SL_RATIO` | `0.30` | Komisyon+kayma maliyetinin stop mesafesine maksimum oranı |
| `MAX_SPREAD_PCT` | `0.0005` | İzin verilen maksimum bid/ask makası (`%0.05`) |
| `MIN_ADX_15M` | `20.0` | Kırılım kurulumu için minimum 15d ADX eşiği |
| `MIN_SIGNAL_SCORE` | `72` | Sinyal üretimi için minimum 0–100 skor eşiği |
| `SIGNAL_EXPIRY_HOURS` | `12` | Takipteki açık sinyallerin zaman aşımı süresi (saat) |
| `DB_PATH` | `data/signals.db` | SQLite sinyal günlüğü dosya yolu |
| `OHLCV_CACHE_TTL_SEC` | `30` | OHLCV önbellek süresi (saniye) |
| `AUTO_SCAN_ENABLED` | `true` | Her 5d mum kapanışında otomatik tarama başlatılsın mı |
| `AUTO_SCAN_COOLDOWN_MIN` | `30` | Aynı parite için tekrar bildirim bekleme süresi (dk) |
| `AUTO_SCAN_MAX_ALERTS_PER_CYCLE` | `3` | Tek tarama döngüsünde gönderilecek maksimum bildirim |
| `MAX_OPEN_POSITIONS` | `3` | Onay sırasında uyarılacak maksimum açık pozisyon sayısı |
| `MAX_SAME_DIRECTION_POSITIONS` | `2` | Aynı yönde izin verilen maksimum açık pozisyon sayısı |
| `DAILY_LOSS_LIMIT_R` | `3.0` | Günlük zarar uyarısı eşiği (R cinsinden) |
| `ENABLE_SETUP_B_REVERSAL` | `false` | Kurulum B (15d Aşırı Uzama Dönüşü) aktif edilsin mi |
| `REQUIRE_BTC_1H_TREND` | `true` | Trend kurulumlarında BTC 1s makro trend uyumu zorunlu mu |
| `BLOCK_VWAP_RESET_HOURS` | `true` | `00:00–01:59 UTC` VWAP sıfırlama saatleri engellensin mi |
| `ENABLE_SESSION_FILTER` | `true` | Yalnızca yüksek likidite seansında sinyal üretilsin mi |
| `SESSION_START_UTC` / `SESSION_END_UTC` | `7` / `16` | Aktif UTC seans saat aralığı (`07:00–16:59 UTC`) |

---

## Kullanım

### 1. Telegram Botunu Başlatma
```bash
python3 -m src.main
```

**Telegram Komutları:**
- `/start` veya `/help` — Yardım menüsü ve aktif risk/oto-tarama ayarlarını gösterir.
- `/scan` — En yüksek hacimli ilk 30 USDT-M paritesini manuel tarar; sinyal yoksa piyasada eşiğe yaklaşan 3 pariteyi özetler.
- `/scan BTC` — Tek bir parite için derin MTF + türev analizi yapar ve sinyal yoksa eleme nedenlerini listeler.
- `/watch on|off` — Her 5 dakikalık mum kapanışında çalışan otomatik taramayı açar/kapatır ve sonraki tarama süresini gösterir.
- `/portfoy` — Başlangıç/güncel kasa ($), net kâr/zarar ($ ve %), günlük PnL, maks düşüş, kurulum dağılımı ve son işlemleri listeler.
- `/open` — Portföyünüzdeki açık onaylı pozisyonları ve TP/SL hedeflerini listeler.
- `/close ID` — Açık bir pozisyonu anlık piyasa fiyatından manuel kapatıp portföye işler.
- `/stats` — Onaylı sinyallerin kazanma oranı ve kurulum bazlı net R performansını gösterir.
- `/clear` (veya `/temizle`) — Sohbetteki son bot mesajlarını temizler.
- `/risk 100 2.0` — Başlangıç kasası (`100 USDT`) ve işlem başı risk (`%2.0`) ayarını anlık günceller.

**Sinyal Kartı Satır İçi Butonları:**
- `⚡ Binance'te Aç` — İlgili paritenin Binance Futures sayfasını doğrudan açar.
- `✅ Onayla` — İşlemi portföye ekler, 60 sn'lik takipçide TP1/TP2/TP3 ve SL gerçekleşmelerini anlık kasa güncellemesiyle bildirir.
- `❌ Reddet` — Sinyali reddeder ve soğuma süresi (30 dk) boyunca aynı paritenin tekrar bildirilmesini engeller.
- `📊 Grafik` — EMA20, VWAP ve etiketli Giriş/SL/TP1–TP3 seviyelerini içeren 5d/15d grafik gönderir.
- `🔄 Yenile` — İlgili pariteyi güncel fiyat ve mumlarla yeniden değerlendirir.

### 2. Komut Satırı (CLI) Tarama ve Backtest
```bash
# Tek seferlik canlı 30 parite taraması
python3 -m src.main --scan-once

# Tek parite canlı tarama
python3 -m src.main --scan-once --symbol BTC

# 8 büyük paritede 30 günlük (8.640 × 5d bar) $100 kasa simülasyonu (Standart Taker)
python3 -m src.main --backtest --symbols BTC,ETH,SOL,BNB,XRP,DOGE,AVAX,LINK --bars 8640 --equity 100 --risk 2.0

# Limit / Maker (%0.02 komisyon) ile 30 günlük backtest
python3 -m src.main --backtest --symbols BTC,ETH,SOL,BNB,XRP,DOGE,AVAX,LINK --bars 8640 --equity 100 --risk 2.0 --maker

# Birim testleri çalıştırma
pytest -q
```

---

## 30 Günlük Backtest Özeti (`8.640` × 5d Bar, 8 Parite, `$100` Kasa, `%2` Risk, Maks 3 Açık / 2 Aynı Yön)

`BTC, ETH, SOL, BNB, XRP, DOGE, AVAX, LINK` üzerinde alınan gözlemlenen sonuçlar (`A + C`, `1h` hiza + `BTC 1h` makro):

| Maliyet / Mod | İşlem (Tüm) | Net R (Tüm) | `$100` Simülasyon (`Max Açık: 3`) | Maks Düşüş (DD) |
| :--- | :---: | :---: | :---: | :---: |
| **Standart Taker (`%0.13`, `min_sl=%0.65`, Seans `07–16 UTC`)** | `92` | **`+2.66R`** | **`$103.80` (`+%3.80`)** | `-%9.3` |
| **Limit / Maker (`%0.05`, `min_sl=%0.40`, Seans `07–16 UTC`)** | `161` | **`+9.13R`** | **`$119.52` (`+%19.52`)** | `-%15.6` |
| **Limit / Maker (`%0.05`, `min_sl=%0.40`, Seans Filtresi Kapalı)** | `295` | **`+18.38R`** | **`$143.33` (`+%43.33`)** | `-%21.8` |
| **Sıfır Komisyon Brüt Kenar (`%0.00`, Seans Filtresi Kapalı)** | `295` | `+40.02R` | `$181.89` (`+%81.89`) | `-%18.3` |

---

## Sorumluluk Reddi

Bu yazılım yalnızca **teknik analiz, karar destek ve istatistiksel test** amaçlıdır; doğrudan otomatik emir iletmez ve yatırım tavsiyesi niteliği taşımaz. Kaldıraçlı kripto vadeli işlemler yüksek sermaye kaybı riski içerir. Gerçek sermaye kullanmadan önce sonuçları `/scan` + `Onayla` ile kağıt üzerinde (paper-trading) doğrulamanız önerilir.
