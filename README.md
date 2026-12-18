# Futures Scalp Copilot (`CryptoMarketAnalist`)

Binance USDT-M Sürekli Vadeli İşlemler (Perpetual Futures) piyasası için geliştirilmiş; **sıfır API maliyetli** 3 aşamalı evren tarayıcı (`Top 60`), `1s/15d` cross-sectional **RSI Isı Haritası**, **coin-bazlı Open Interest (`sumOpenInterest`) + Taker akışı** kurulumları, yerel tahmini likidasyon kümesi + canlı `!forceOrder@arr` WebSocket akışı, ATR tabanlı risk/kaldıraç planlama, SQLite canlı sinyal/portföy günlüğü ve **Türkçe Telegram botu** içeren analiz sistemidir.

---

## Temel Özellikler

- **Hızlı 3 Aşamalı Asenkron Tarayıcı (`Top 60`, `~$20M+` hacim):**
  1. **Aşama 1 (Toplu Keşif):** 3 REST çağrısı ile aktif USDT-M paritelerini (stabil coin bazlı çiftler hariç) 24s hacme göre sıralar; `TOP_N_PAIRS=60` ve `MIN_QUOTE_VOLUME_USDT=20M` alt sınırıyla fonlama oranı ve spread bilgisini alır.
  2. **Aşama 2 (RSI Heatmap & Seçici 5d):** `asyncio.Semaphore(10)` ve 30 sn TTL önbelleği ile tüm paritelerin `1s`/`15d` kapanmış mumlarını (`iloc[:-1]`) çekip `1s/15d` **RSI14 yüzdelik sıra matrisini** çıkarır. `5d` mumları yalnızca `1s/15d` trend + RSI Heatmap veya `1s` OI ön koşulunu geçen adaylar için çekilir (~%80 daha az REST çağrısı).
  3. **Aşama 3 (Türev & Likidasyon Zenginleştirme):** Kısa listeye giren adaylar için **coin-bazlı `sumOpenInterest`** (`15d/1s/3s`), `takerlongshortRatio` (`1s`), ilk 20 kademe emir defteri dengesizliği ve hacim-ağırlıklı kovalanmış yerel likidasyon kümesi (`10x/25x/50x`) hesaplanır.
- **Canlı Likidasyon Akışı:** Arka planda anahtarsız `wss://fstream.binance.com/ws/!forceOrder@arr` WebSocket akışını dinleyerek son 15 dk / 1 sa gerçekleşen LONG/SHORT likidasyonlarını kartlarda ve `/heatmap` çıktısında gösterir.
- **Canlı Takip & Kalıcı Ayarlar:** Onaylanan sinyaller 60 sn'de bir `OPEN` durumundan itibaren idempotent olarak tekrar oynatılır (`5d` kurulumlar `12s`, `1s` kurulumlar `24s` zaman aşımı, `312` `5m` bar). `/risk` ayarları SQLite `kv_settings` tablosunda kalıcı tutulur.

---

## Mimari ve Klasör Yapısı

```text
CryptoMarketAnalist/
├── pyproject.toml                          # Proje ve pytest yapılandırması
├── .env.example                            # Örnek ortam değişkenleri
├── deploy/
│   └── futures-scalp-copilot.service       # Örnek systemd --user servis dosyası
├── src/
│   ├── config.py                           # Pydantic tabanlı yapılandırma (Settings)
│   ├── main.py                             # CLI (--scan-once, --backtest) ve Telegram bot girişi
│   ├── exchange/
│   │   └── binance_client.py               # Asenkron CCXT Binance USDT-M istemcisi (coin-OI + taker)
│   ├── analysis/
│   │   ├── indicators.py                   # EMA, Wilder RSI/ATR/ADX, UTC VWAP, BB-Z, Donchian
│   │   ├── market_map.py                   # RSI heatmap, yerel likidasyon haritası ve canlı WS takipçi
│   │   ├── scorer.py                       # BTC şok/makro filtresi, Kurulum A–F ve 0–100 puanlama
│   │   └── scanner.py                      # 3 aşamalı tarayıcı, heatmap üretici ve tek parite analizi
│   ├── risk/
│   │   └── planner.py                      # ATR stop, adaptif TP1–TP3, net R:R ve güvenli kaldıraç
│   ├── backtest/
│   │   └── runner.py                       # Zero-lookahead backtest motoru ve portföy simülatörü
│   ├── storage/
│   │   └── journal.py                      # SQLite sinyal günlüğü, 12s/24s takipçi ve kv_settings
│   └── bot/
│       ├── chart.py                        # mplfinance 5d/15d/1s grafik (Liq Tuzak/Hedef dahil)
│       └── telegram_app.py                 # Türkçe Telegram komutları, /heatmap ve oto-tarama
└── tests/
    ├── test_analysis_and_risk.py           # Kurulum A/B/C, veto ve risk planı testleri
    ├── test_backtest_and_journal.py        # İdempotent günlük, 1s expiry, kv_settings ve backtest
    └── test_market_map_and_oi.py           # RSI heatmap, liq haritası, WS takipçi ve D/E/F testleri
```

---

## Strateji Kurulumları ve Filtreler

### Aktif Kurulumlar — Alpha Ensemble v2
| Kurulum | TF | Çalışma Penceresi | Çıkış / Süre | Özet Kural |
| :--- | :---: | :---: | :---: | :--- |
| **G** — Asya Aralığı Kırılımı (`ASIA_RANGE_BO`) | `1s` | `07–16 UTC` | `TBE 3.0R` (`+1R → BE`, `48s`) | `00–07 UTC` Asya aralığı (`>=5` bar) hacimli (`>=1.2x`) kırılım + kapalı `4s` EMA20/EMA50 trend uyumu. `350.8` gün `4/2`: `+111.3R`, `PF 1.22` (`48/48` plato pozitif). |
| **I** — Volatilite Sıkışma Kırılımı (`BB_SQUEEZE_BO`) | `1s` | `7/24` | `TBE 3.0R` (`+1R → BE`, `48s`) | Önceki `100s` BB genişlik yüzdeliği `< %25` + `|BB_z| > 2.0` + hacim `>=1.5x` + kapalı `4s` EMA20/EMA50 uyumu. `350.8` gün `4/2`: `+131.8R`, `PF 1.29` (küme-ayarlı `t=+3.71`). |
| **H** — 4s Trend İçi RSI Dönüşü (`RSI_HOOK_PULLBACK`) | `1s` | `7/24` | `TBE 3.0R` (`+1R → BE`, `48s`) | Hem parite hem BTC kapalı `4s` EMA20/EMA50 uyumu + `RSI14` `40` üstüne yeşil / `60` altına kırmızı dönüş. `350.8` gün `4/2`: `+72.7R`, `PF 1.23` (`ASIA` korelasyonu `0.10`). |
| **E** — Long Likidasyon Tepkisi (`LONG_LIQ_FLUSH`) | `1s` | `7/24` | Sabit `2.0R` (`36s`) | **Yalnızca LONG.** `3s` düşüş `<= -%2.5`, `3s` coin-OI `<= -%2.5` ve hacim `>= 1.4x`. *(Not: Binance OI limiti nedeniyle yalnızca `20.6` gün test edildi; `5m` replay `+17.2R`, `PF 3.15`.)* |
| **D** — Sıkışmış Pozisyon Dönüşü (`CROWDED_SQUEEZE`) | `1s` | `7/24` | `TBE 3.0R` (`+1R → BE`, `36s`) | `1s RSI <= 34` / `>= 66`, `3s` coin-OI `>= +%2.5`, dönüş mumu ve `1s` Taker onayı (`>1.05` / `<0.95`). *(Not: `20.6` gün OI verisi; `5m` replay `+5.8R`, `PF 1.50`.)* |

- **Birleşik `G+I+H` Çekirdek (`350.8` gün, `2026-01..2026-12`, Taker `%0.13` RT + gerçek `8s` fonlama, `4` açık / yön maks `2`, Demo `50/60` parite):** `N=1,351 (3.9/gün)`, `PF 1.28`, `+165.3R`, `DD 20.3R`, `Sharpe 3.48`, `Q1/Q2/Q3/Q4 = +43/+50/+32/+41`, `11/12` ay pozitif, `36/36` çıkış platosu ve `50/50` Monte Carlo rastgele sıralama pozitif.
- **Demo Takipçi İzolasyonu:** Demo (`demo=True`) pozisyonlar asla mainnet OHLCV ile kapatılmaz veya SL/TP emirleri silinmez. Yalnızca `demo-fapi.binance.com` gerçek kontrat ve `income` kayıtları üzerinden izlenir; `only_if_flat=True` koruması, eksik sunucu SL oto-yenileme ve kapalı `1s` barda `+1R → BE` taşıma aktiftir.

### Varsayılan Kapalı Kurulumlar (`.env` ile açılabilir)
- **A** — `TREND_PULLBACK` (`5d`, `ENABLE_SETUP_A_PULLBACK=false`): Dar stop nedeniyle Taker sürtünmesine duyarlı; yerini aynı pencerede daha yüksek verimli `G:Asya` aldı.
- **B** — `EXTREME_REVERSAL` (`15d`, `ENABLE_SETUP_B_REVERSAL=false`): `21–30` günlük testte negatif.
- **C** — `MOMENTUM_BREAKOUT` (`5d`, `ENABLE_SETUP_C_BREAKOUT=false`): `20.1` günlük Taker testinde her iki yarıda negatif (`-1.98R`, `PF 0.84`).
- **F** — `OI_EXPANSION_BREAKOUT` (`1s`, `ENABLE_SETUP_F_OI_BREAKOUT=false`): Tam `5m` bar-bar tekrar + canlı kapanış OI testinde `N=73`, `-1.04R` (`PF 0.97`, `DD %10.8`).

### Zorunlu Veto Kapıları
- **Makas & Fonlama:** `spread <= %0.05`; LONG için `funding > +%0.05`, SHORT için `funding < -%0.05` engellenir.
- **BTC Şok & Trend:** `> 1.5x ATR` ters şoklar `A/D/F`'yi engeller (`E` tasfiye tepkisi olduğu için uyarı ile izin verilir). `A` ayrıca `BTC 1s` makro ve `15d` yön uyumuna tabidir.
- **VWAP Sıfırlama & Seans (`5d/15d`):** `00:00–01:59 UTC` VWAP reset ve `07:00–16:59 UTC` dışı yalnızca `5d/15d` kurulumlarını kapatır; `1s` `D/E/F` `7/24` aktiftir.
- **Likidasyon Haritası:** `SL` yakınındaki (`0.3–1.5× SL`) tahmini yoğun küme kartta `⚠️ SL Likidasyon Tuzağı` ve grafikte kesikli çizgi olarak gösterilir (`ENABLE_LIQ_TRAP_PENALTY=false`; `true` yapılırsa `-15` puan düşer).

---

## Risk, Çıkış ve Kaldıraç Matematiği

- **Stop Mesafesi:** `A` → `2.0 × ATR_5m` (`%0.65–%3.50`); `D/E/F` → `2.0 × ATR_1h` (`%0.65–%6.50`). Gidiş-dönüş maliyetinin (`2 × taker_fee + slippage`) stoba oranı `<= %30`.
- **Hedefler:** `A/F` → `TP1 1.2R / TP2 2.0R / TP3 3.0R`; `D/E` → `TP1 1.2R / TP2 1.8R / TP3 2.6R`.
- **Adaptif Parçalama:** Borsa `min_notional` sınırına göre otomatik `%40/%40/%20`, `%50/%50` veya `%100 TP2`. `TP1` sonrası stop `-0.35R`, `TP2` sonrası komisyon dahil başabaş (`BE`) çekilir.
- **Güvenli İzole Kaldıraç:** `min(MAX_LEVERAGE, floor(1 / (sl_pct × 2.2)))` (teminat tavanı kasanın `%50`'si).

---

## Kurulum ve Yapılandırma

**Gereksinimler:** Python `3.11+`

```bash
git clone https://github.com/ilkay-alti/futures-scalp-copilot.git
cd futures-scalp-copilot
pip3 install -e .
cp .env.example .env
```

Başlıca `.env` değişkenleri:

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_ALLOWED_USER_IDS` | `""` | Bot token'ı ve izinli kullanıcı ID'leri (virgüllü) |
| `TOP_N_PAIRS` / `MIN_QUOTE_VOLUME_USDT` | `60` / `20000000` | Taranacak maksimum parite ve 24s hacim alt sınırı |
| `ACCOUNT_EQUITY_USDT` / `RISK_PER_TRADE_PCT` | `1000.0` / `1.0` | Varsayılan kasa ve risk (`/risk` ile SQLite'ta kalıcı) |
| `TAKER_FEE_PCT` / `SLIPPAGE_PCT` | `0.0005` / `0.0003` | Tek yön taker komisyonu ve kayma payı |
| `MIN_SL_PCT` / `MAX_SL_PCT` / `MAX_SL_PCT_1H` | `0.0065` / `0.035` / `0.065` | `5d` ve `1s` stop mesafesi sınırları |
| `SIGNAL_EXPIRY_HOURS` / `SIGNAL_EXPIRY_HOURS_1H` | `12` / `24` | Canlı takipçi zaman aşımı (saat) |
| `ENABLE_RSI_HEATMAP_FILTER` | `true` | `A` için `1s Lider + 15d Dip` sert filtresi |
| `RSI_HEATMAP_1H_MIN_PCT` / `RSI_HEATMAP_15M_MAX_PCT` | `60.0` / `55.0` | LONG ısı haritası yüzdelik eşikleri (SHORT simetrik) |
| `ENABLE_SETUP_B_REVERSAL` / `ENABLE_SETUP_C_BREAKOUT` | `false` / `false` | Kapalı kurulum bayrakları |
| `ENABLE_SETUP_D_CROWDED_SQUEEZE` / `ENABLE_SETUP_E_LONG_LIQ_FLUSH` | `true` | Aktif `1s` coin-OI kurulum bayrakları (`F` varsayılan `false`) |
| `ENABLE_LIQ_TRAP_PENALTY` / `LIQ_TRAP_PENALTY_PTS` | `false` / `15` | SL yakını likidasyon tuzağı puan cezası |
| `ENABLE_LIQ_STREAM` | `true` | Canlı `!forceOrder@arr` WebSocket dinleyicisi |
| `BINANCE_DEMO_API_KEY` / `BINANCE_DEMO_API_SECRET` | `""` | `demo.binance.com` (`Enable Futures`) anahtarları (yalnızca `demo-fapi.binance.com` kilitli) |
| `DEMO_EXECUTION_MODE` | `manual` | Demo modu: `off` / `manual` (`✅ Demo'da Aç`) / `auto` (`/demo` ile değişir) |
| `DEMO_MAX_PRICE_DEVIATION_PCT` / `DEMO_MAX_NOTIONAL_USDT` | `0.005` / `2000.0` | Mainnet-demo maks fiyat sapması ve emir başı tutar tavanı |

---

## Kullanım

```bash
# Telegram botunu başlatma
python3 -u -m src.main

# Tek seferlik CLI tarama / tek parite
python3 -m src.main --scan-once
python3 -m src.main --scan-once --symbol BTC

# systemd --user ile sürekli çalıştırma
mkdir -p ~/.config/systemd/user
cp deploy/futures-scalp-copilot.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now futures-scalp-copilot
journalctl --user -u futures-scalp-copilot -f

# Birim testleri
pytest -q
```

**Telegram Komutları:** `/scan` (ve `/scan BTC`), `/heatmap` (`/isi`), `/portfoy`, `/open`, `/close ID`, `/watch on|off`, `/risk 100 1.0`, `/stats`, `/durum` (`/status`), `/demo` (`auto|manual|off`), `/kill` (acil kapat), `/clear` (`/temizle`), `/help`.

---

## Backtest Özeti (`20.1 Gün`, `Top 60`, `$100` Kasa, Maks 3 Açık / 2 Aynı Yön)

`2026-11-27` – `2026-12-18 UTC` (`Binance 1h OI 500` bar penceresi, `5m` bar-bar tekrar, gerçek coin-OI/taker/fonlama):

| Mod (`A+C+D+E+F` Birleşik) | Risk | İşlem | WR | PF | Net R (`H1 / H2`) | Kasa (`$100` →) | Maks DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Taker (`%0.13`, `min_sl %0.65`)** | `%1.0` | `60` | `%56.7` | `1.50` | `+12.27R` (`+3.9 / +8.4`) | **`$112.59` (`+%12.6`)** | `%4.5` |
| **Taker (`%0.13`, `min_sl %0.65`)** | `%2.0` | `60` | `%56.7` | `1.50` | `+12.27R` (`+3.9 / +8.4`) | **`$125.77` (`+%25.8`)** | `%8.8` |
| **Maker (`%0.045`, `min_sl %0.45`)** | `%1.0` | `62` | `%59.7` | `1.85` | `+20.01R` (`+8.6 / +11.4`) | **`$121.57` (`+%21.6`)** | `%4.5` |
| **Maker (`%0.045`, `min_sl %0.45`)** | `%2.0` | `62` | `%59.7` | `1.85` | `+20.01R` (`+8.6 / +11.4`) | **`$146.41` (`+%46.4`)** | `%8.8` |

*Not: Bu test eşiklerin seçildiği pencereyle örtüşür (in-sample) ve bugünkü Top 60 hacmini kullanır; `Setup C` bu testte Taker'da `-1.98R` verdiği için sonrasında varsayılan kapatılmıştır.*

---

## Sorumluluk Reddi

Bu yazılım yalnızca **teknik analiz, karar destek ve istatistiksel test** amaçlıdır; otomatik emir iletmez ve yatırım tavsiyesi değildir. Kaldıraçlı kripto vadeli işlemler yüksek sermaye kaybı riski taşır.
