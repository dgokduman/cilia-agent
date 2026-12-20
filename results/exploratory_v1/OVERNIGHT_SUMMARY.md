# Gece özeti: `overnight_exploratory_v1` (19-20 Aralık 2026)

**Durum:** KEŞİFSEL (exploratory), ön-kayıtlı değil. Protokol (`docs/EXPLORATORY_PROTOCOL.md`) aramalar başlamadan
önce commit'lendi; 2 epoch'luk maliyet pilotu ise protokol commit'inden yaklaşık 4 dk önce başlamıştı (Bölüm 8).
**Yalnız validation, yöntem başına 1 tekrar.** Test split'ine dokunulmadı; burada hiçbir sayı test sonucu değildir.
`main_v1` donmuş haliyle duruyor (bkz. Doğrulama). Saatler yerel saat (+03), aksi belirtilmedikçe.

Kaynaklar: üç ayrı olgu toplayıcının bulguları ve bu özet yazılırken yeniden kontrol edilen `trials.md`,
`summary.json`, `best_weights.json`, kampanya ve pilot logları, görsel özet JSON'ları. Bu özeti hazırlayan ajan hiçbir
cilia görüntüsünü, paneli, contact sheet'i veya galeriyi açmadı; yalnız public BBBC038 demo contact sheet'ine baktı.

---

## 1. Kısa sonuç (5 madde)

1. **Kampanya planlandığı gibi bitti.** LLM+reflection 7, TPE 8 deneme; 0 başarısız, 0 reddedilen, 1 kesilmiş
   (TPE t07, 67/100 epoch). Toplam 365.5 dk duvar saati; çıkış kodu 0, saat 06:18'de, yani 07:30 deadline'ı devreye
   girmedi.
2. **Validation'da (tek tekrar) TPE önde** (main_v1'de TPE test'te öndeydi; validation'da ise LLM+R +0.003
   öndeydi). En iyi TPE: 0.3645 mask mAP50-95 (YOLO11n-seg/640/100 ep/lr0 0.001/heavy, mAP50 0.8493). En iyi LLM+R:
   0.3426 (YOLO11m-seg/640/50 ep/lr0 0.003/default, mAP50 0.8028). Fark 0.022. İki tek koşu arasındaki farkın SD'si
   0.020 (tek koşu SD 0.014), 0.04'ün (~%95) altındaki farklar gürültü sayılıyor; dolayısıyla bu bir üstünlük kanıtı
   değil. TPE, LLM'in son en iyisini 39.5 GPU-dk'da geçti; LLM aynı skora 154.5 GPU-dk'da ulaştı.
3. **Agent curve aracını yalnız dürtülünce (nudge) kullandı.** `get_trial_curve` 6 kez çağrıldı, 6'sı da nudge'ın
   hemen ardından; kendiliğinden hiç çağırmadı. Curve'den sonraki gerekçeler curve'deki sayılara atıf yaptı (en iyi
   epoch, son değer, val loss; çoğu DIAGNOSTICS bloğunda da vardı), okunan curve her seferinde nudge'ın örnek verdiği
   denemeydi ve D5'te curve yanlış okundu (6.1-6.2). Ayrıca 7 dersin birkaçı yanlış (ör. "<200 images"), 7 tahminin
   6'sı fazla iyimser (ortalama +0.066, main_v1'deki LLM+R ile aynı büyüklükte) ve son kararda maliyet tablosunu
   yanlış okuyarak 138 GPU-s'yi kullanmadan bıraktı.
4. **Teşhis.** Tarihsel `best_99.pt` [H] bizim val'de mask mAP50 0.974 / mAP50-95 0.508 veriyor ve train'den val'e
   düşüş göstermiyor: bu bir sızıntıyla **tutarlı, kanıt değil**. ".90 üstü" hedef büyük olasılıkla **mask mAP50**
   (checkpoint'e gömülü mask mAP50 .957; eski raporun ~.93 "AP50"sinin mask mı box mı olduğu doğrulanmadı); seçim
   metriğimiz mAP50-95 ise başka bir metrik. Bu gece görülen en yüksek mask mAP50 0.8645 (TPE t07, kesilmiş);
   seçilen modellerde 0.8493 ve 0.8028.
5. **main_v1 ve test dokunulmamış; makalenin negatif ana sonucu değişmiyor.** Ayrı bir "exploratory extension"
   taslağı `paper/sections/exploratory_draft.tex` dosyasında hazır ve `main.tex`'e eklenmedi. Eklenip eklenmeyeceğine
   siz karar vereceksiniz.

---

## 2. Ne tamamlandı (brief §6 kontrol listesi; [x] tamam, [~] kısmen, [ ] yok)

- [~] **Kısmen: yeni frame/label üretilmedi; eşleşme yalnız train+val için (796 kare) hash ile doğrulandı, 996'nın
  tamamı bu gece doğrulanmadı.** Kampanyanın veri hash'i (`3201659f...`, yalnız train ve val) main_v1 fingerprint'iyle
  aynı. Manifestlerde 596 train / 200 val var. `results/exploratory_v1/diagnostics/labels_summary.json`:
  tüm görüntüler 720x480; 1005 / 399 instance; 14 / 6 boş görüntü. Label kusuru yok (sınır dışı, dejenere, çok küçük veya
  kopya etiket yok); kendini kesen polygon sayısı train'de 9, val'de 1 (DIAGNOSIS §4).
  *Sınır:* test split'e dokunulmadığı için 996'nın tamamı bu gece yeniden sayılmadı. Kaynak ZIP ile eşleşme Tarık'ın
  kontrolüne dayanıyor (brief §1).
- [~] **main_v1 checkpoint'lerinden gerçek renkli instance maskeleri** (üretildi: GT / prediction / comparison, aynı
  örnekler, galeri; brief §2.7'deki gözle kontrol yapılmadı, yalnız aynı çizicinin public BBBC038 çıktısına bakıldı).
  18 seçimin tamamı (6 yöntem x 3 tekrar, LLM+R ve TPE dahil), 20 val görüntüsünde panel, contact sheet ve
  `index.html`: `~/cilia_private/visualizations/main_v1_val/`. 200 val görüntüsünün tamamı için yalnız metrikler:
  `~/cilia_private/visualizations/main_v1_val_all/`. Toplu sayılar:
  `results/exploratory_v1/visual_error_analysis/main_v1_val_summary.json`.
  *Açık:* görsellere hiçbir ajan bakmadı. Brief §2.7'deki gözle kontrolü siz özel ortamda yapmalısınız.
- [x] **Genişletilmiş deneyin config / pilot / fingerprint / trace / training logları ve deneme tablosu.**
  `configs/exploratory/campaign.yaml`, `configs/exploratory/search_space.yaml`; `results/exploratory_v1/pilot_costs.json`,
  `campaigns/_pilot/logs/pilot_costs_20261219-194722.log`; `campaigns/overnight_exploratory_v1/campaign_fingerprint.json`;
  `campaigns/overnight_exploratory_v1/{llm_reflection,tpe}/r0/` (`trials.jsonl`, `manifest.json`, `ledger.json`,
  `events.jsonl`, `search_result.json`, LLM için `llm_transcript.jsonl`, her denemenin `train/results.csv` ve
  `args.yaml` dosyaları); `campaigns/overnight_exploratory_v1/logs/run_campaign_20261219-211302.log`.
  Tablo: `results/exploratory_v1/trials.csv` ve `trials.md` (requested ve completed epoch ayrı sütunlarda), ayrıca
  Bölüm 4. *Not:* `campaigns/` gitignore'da, bu yüzden trace ve loglar yalnız yerelde duruyor.
- [x] **Yeni seçilmiş ağırlıklar ve anonim mask karşılaştırmaları.** `results/exploratory_v1/best_weights.json`:
  LLM+R t04 `campaigns/overnight_exploratory_v1/llm_reflection/r0/trials/llm_reflection-r0-t04/train/weights/best.pt`
  (sha256 `98164d4d7c62...`), TPE t05 `campaigns/overnight_exploratory_v1/tpe/r0/trials/tpe-r0-t05/train/weights/best.pt`
  (sha256 `fcf487c3f25c...`). Galeriler: `~/cilia_private/visualizations/exploratory_val/` (20 görüntü) ve
  `exploratory_val_all/` (200 görüntü, yalnız metrikler). Toplu sayılar:
  `results/exploratory_v1/visual_error_analysis/exploratory_val_summary.json`.
- [ ] **Yeni denemelerin öğrenme eğrisi figürü yok.** Epoch başına veri `trials.jsonl` (result.curve) ve her denemenin
  `results.csv` dosyasında duruyor, ama çizilmedi. `diagnostics/fig1-fig4` main_v1'e ait. Bu kampanya için yalnız
  any-time eğrisi var: `results/exploratory_v1/figures/anytime.png` (commit'lenebilir kopya; birebir aynı
  `results/exploratory_v1/anytime.png` ise `*.png` kuralı nedeniyle gitignore'da).
- [x] **Agent'ın gördüğü somut hatalar, gerekçeleri, gerçek reflection örnekleri, ölçülen iyileşme ve iyileşmemeler:**
  Bölüm 6. AP50 ile mAP50-95 farkı ve tarihsel skorun sınırları: Bölüm 5.
- [~] **`OVERNIGHT_SUMMARY.md`** (bu dosya). Mevcut sonuçların üzerine yazılmadığı Bölüm 12'de doğrulanıyor.
  **Ne eksik** (brief §6): yeni denemelerin öğrenme eğrisi figürü; galerilerin gözle kontrolü; 996 karenin tamamının bu
  gece doğrulanması; otomatik post-process (muhtemelen elle çalıştırıldı, Bölüm 8); 768 px ve lrf / warmup_bias_lr
  denemeleri.
- [x] **Rapor için ayrı, dürüst exploratory extension önerisi:** `paper/sections/exploratory_draft.tex` (İngilizce,
  yaklaşık 340 kelime ve bir tablo; `main.tex`'e eklenmedi; ana sonucu değiştirmiyor; tek başına IEEEtran + `main.tex`
  preamble'ıyla hatasız ve overfull box'sız derleniyor).
- [x] **Hoca demosu (public BBBC038, gerçek agent ve gerçek kısa eğitim, sentetik değil).** Tekrar çalıştırılabilir akış:
  `scripts/demo_bbbc038.sh` (commit `5383551`). Son koşu `campaigns/viva_20261220-034510/` (klasör adındaki saat UTC,
  yerelde 06:45), galeri `~/cilia_private/visualizations/bbbc038_demo/index.html`. Demo tamamlandı: 4 deneme, 222.1 GPU-s,
  15 LLM çağrısı, 0 repair, seçilen `llm_reflection-r0-t01` (BBBC038 val mask mAP50-95 0.3494). Görsel özet 10 görüntüde:
  pixel IoU 0.736 ve Dice 0.808 (görüntü ortalaması), P@.5 0.599 ve R@.5 0.812 (mikro; görüntü ortalaması P 0.740,
  R 0.774). Contact sheet'te gerçek yarı saydam GT (yeşil), tahmin (mor) ve
  karşılaştırma maskeleri var. Kopyası: `docs/figures/bbbc038_demo_contact.png` (untracked; gitignore istisnası nedeniyle
  commit'lenebilir). `bbbc038_demo_check/` ise **sentetik** bir görselleştirici testi (bozulmuş GT), model çıktısı değil.
  Demo uyarıları Bölüm 8 ve 10'da.

---

## 3. Gerçek çalışma süresi

| Aşama | Yerel saat | Duvar saati | GPU / hesap |
|---|---|---:|---|
| Exploratory pilot (2 epoch, 12 hücre + 6 warm-up) | 22:47:22 - 23:04:00 | 16.6 dk | MPS: ölçülen hücreler 809.1 s + warm-up 186.3 s; tamamı pilde |
| main_v1 görselleştirme A, ilk koşu (20 görüntü) | 22:54:21 - 23:02:43 | 8.4 dk | CPU |
| main_v1 görselleştirme B, ilk deneme | 23:02:53 - 23:03:14 | 0.35 dk (21 s; exit 143 = SIGTERM ile durduruldu, ardından A baştan tekrarlandı; Bölüm 8) | CPU |
| main_v1 görselleştirme A, tekrar | 23:05:09 - 00:12:58 | 67.8 dk (4066 s; yaklaşık 1 saatlik uyku dahil) | CPU, 2 thread |
| main_v1 görselleştirme B (200 görüntü, 18 model) | 00:12:58 - 00:46:47 | 33.8 dk (2025 s) | CPU, LLM t00-t02 ile çakıştı |
| Teşhis CPU re-validation (18 seçim) | 22:49:59 (log oluşturulma) - 00:20:20 (`val_selected.json`) | 1842 s (`time.perf_counter`; macOS'ta uyku sırasında ilerlemiyor, yani uyku hariç) | CPU, 2 thread; pilot, görsel işi A ve LLM t00 (ve t01'in ilk ~1 dk'sı) ile çakıştı |
| Teşhis CPU re-validation (best_99) | 00:20:36 - 00:35:11 (`historical_val.json`) | ~14.6 dk | CPU; LLM t01 ile çakıştı |
| **Kampanya: LLM+reflection r0** | 00:13:03 - 03:19:15 | 186.2 dk (11170.7 s) | 10662.0 GPU-s = 177.7 GPU-dk; LLM 457.4 s (32 çağrı) |
| **Kampanya: TPE r0** | 03:19:15 - 06:18:35 | 179.3 dk (10759.6 s) | 10759.5 GPU-s = 179.3 GPU-dk |
| **Kampanya toplam** | 00:13:03 - 06:18:35 | 365.5 dk | 21421.4 GPU-s = 357.0 GPU-dk (bütçe 2 x 180 GPU-dk) |
| Post-process: tablolar (`summary.json`, `trials.*`, `best_weights.json`, `anytime.png`) | dosya saatleri 06:45 | ~27 dk gecikmeyle (Bölüm 8) | CPU |
| Post-process: görseller (`exploratory_val` 20 + `_all` 200 görüntü, 5 model) | 06:45:43 - 06:46:59 | 27.5 s + 47.2 s | CPU, 4 thread |
| BBBC038 demo (arama + galeri) | 06:45:10 - 06:51:37 | ~6.5 dk (arama 379 s, galeri 5.3 s) | 222.1 GPU-s MPS |

---

## 4. Deneme tablosu (15 deneme, validation)

P/R değerleri eğitim sırasındaki curve'den, en iyi epoch'ta alındı; mAP değerleri `best.pt`'nin son re-validation'ından
geliyor. "Tahmin" sütunu, LLM'in denemeden önce bildirdiği beklenen val mAP50-95.

| Yöntem | Deneme | Model | Çöz. | Ep (istenen/tamam.) | lr0 | Aug | P | R | mAP50 | mAP50-95 | GPU s | Durum | Tahmin |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| LLM+R | t00 | yolo11n-seg | 512 | 30/30 | 0.001 | light | 0.7827 | 0.7118 | 0.7357 | 0.2798 | 332.9 | completed | 0.45 |
| LLM+R | t01 | yolo11s-seg | 512 | 75/75 | 0.003 | default | 0.8566 | 0.6886 | 0.7623 | 0.2951 | 1414.1 | completed | 0.42 |
| LLM+R | t02 | yolo11s-seg | 512 | 30/30 | 0.003 | heavy | 0.8202 | 0.6747 | 0.7844 | 0.2861 | 583.1 | completed | 0.34 |
| LLM+R | t03 | yolo11m-seg | 512 | 75/75 | 0.003 | default | 0.8470 | 0.7995 | 0.7948 | 0.3102 | 3428.8 | completed | 0.35 |
| LLM+R | **t04** | yolo11m-seg | 640 | 50/50 | 0.003 | default | 0.9314 | 0.7145 | 0.8028 | **0.3426** | 3511.5 | completed (seçilen) | 0.34 |
| LLM+R | t05 | yolo11n-seg | 512 | 75/75 | 0.003 | default | 0.8303 | 0.6967 | 0.7455 | 0.2957 | 831.3 | completed | 0.355 |
| LLM+R | t06 | yolo11s-seg | 512 | 30/30 | 0.003 | default | 0.8109 | 0.7199 | 0.7676 | 0.3055 | 560.2 | completed | 0.32 |
| TPE | t00 | yolov8m-seg | 640 | 20/20 | 0.01 | light | 0.8178 | 0.6692 | 0.7483 | 0.3065 | 1097.3 | completed | - |
| TPE | t01 | yolov8n-seg | 640 | 30/30 | 0.01 | default | 0.7824 | 0.6847 | 0.7390 | 0.2990 | 445.9 | completed | - |
| TPE | t02 | yolo11s-seg | 640 | 30/30 | 0.0003 | heavy | 0.8256 | 0.7318 | 0.7877 | 0.3509 | 828.8 | completed | - |
| TPE | t03 | yolo11s-seg | 512 | 75/75 | 0.001 | heavy | 0.8363 | 0.7368 | 0.8023 | 0.3122 | 1420.7 | completed | - |
| TPE | t04 | yolov8m-seg | 512 | 10/10 | 0.0003 | default | 0.8460 | 0.7569 | 0.7788 | 0.3208 | 361.1 | completed | - |
| TPE | **t05** | yolo11n-seg | 640 | 100/100 | 0.001 | heavy | 0.8711 | 0.7419 | 0.8493 | **0.3645** | 1566.0 | completed (seçilen) | - |
| TPE | t06 | yolo11n-seg | 640 | 20/20 | 0.001 | heavy | 0.8005 | 0.7141 | 0.8026 | 0.3168 | 320.7 | completed | - |
| TPE | t07 | yolo11m-seg | 640 | 100/**67** | 0.001 | heavy | 0.8366 | 0.7824 | **0.8645** | 0.3582 | 4719.0 | **truncated** | - |

Özet: LLM+R 7 deneme, 10662.0 / 10800 GPU-s, 138.0 s artık, `searcher_stop`. TPE 8 deneme, 10759.5 / 10800 GPU-s,
40.5 s artık (130 s'lik minimum denemenin altında), `budget_exhausted`, 1 TPE duplicate, 0 fallback. Tüm denemelerin
ortalama val mAP50-95'i: LLM 0.3021, TPE 0.3286.

---

## 5. Kazanımlar ve teşhis

### 5.1 main_v1 teşhisi (`results/exploratory_v1/diagnostics/DIAGNOSIS.md`; kampanya bitmeden yazıldı)
- 18 main_v1 seçimi CPU'da yeniden doğrulandı: SHA-256 değerlerinin hepsi tutuyor, kayıtlı mAP50-95'ten en büyük sapma
  2.2e-4. En iyi tek checkpoint `llm_reflection-r2-t02` (yolov8s-seg/640/20 ep/lr0 0.001/default): mask mAP50-95 0.3513,
  mAP50 0.8210.
- Kendi tarifimizde 20-30 epoch'tan sonra ölçülebilir kazanç yok (50 epoch: 3 seed'de 0.328 +- 0.016). Ölçülen en büyük
  etkenler çözünürlük (512 -> 640: +0.032 +- 0.004) ve model boyu (n -> s: +0.027 +- 0.004).
- **Gürültü tabanı:** aynı config'in tekrarları arasında havuzlanmış SD 0.014. İki tek koşu arasındaki farkın SD'si
  0.020, bu yüzden 0.04'ün altındaki farklar gürültü sayılıyor. Aşağıdaki karşılaştırmaların hepsi bu ölçüyle okunmalı.
- Veri: val objeleri train'dekilerden küçük (medyan alan 592 px², train'de 750 px²); val instance'larının %93'ü 32²
  px'in altında. Kayıt dengesizliği var: tek bir val kaydı 399 instance'ın 184'ünü içeriyor, ilk 3 kayıt %91'ini.

### 5.2 Tarihsel `best_99.pt` [H]: olası sızıntı, karşılaştırılamaz, hiçbir zaman seçilemez
- [H] bizim val'de: mask mAP50 0.9742 / mAP50-95 0.5076, P 0.9661, R 0.9449; box 0.9738 / 0.6232. Train split'te:
  mask 0.9741 / 0.4542. Kendi gömülü (doğrulanmamış) split'inde: mask 0.9571 / 0.4407.
- Sızıntı yorumu iki gözleme dayanıyor. [H] train'den val'e düşmüyor (box 0.623 -> 0.623); bizim modelimiz düşüyor
  (0.562 -> 0.361). Bu, [H]'nin val karelerimizi veya bunların neredeyse kopyalarını eğitimde görmüş olmasıyla
  **tutarlı, kanıt değil**: eğitim listesi elimizde yok.
- Tarif bizim arama alanımızın dışında: Ultralytics 8.3.15, lrf 0.001, warmup_bias_lr 0.1, patience 20, mosaic 0 ile
  default'un scale/translate/hsv_v değerlerinin birleşimi (mosaic 0 tek başına light profilimizde var), hsv_s 0.7 ve
  hsv_h 0.015 (bizim tüm denemelerimizde 0), eğitimde overlap_mask true. Tarif bizim split'imizde sızıntısız hiç
  koşulmadı, dolayısıyla açığın ne kadarını kapatacağı bilinmiyor.
- Bağımsız sayılan tek tarihsel rakam, önceki çalışmanın dış setindeki mask 0.232 / box 0.317. Bu rakam best_99.pt olduğu
  doğrulanmamış bir modelden geliyor ve o setin kayıtlarımızla örtüşmesi hiç kontrol edilmedi.

### 5.3 AP50 ile mAP50-95 aynı metrik değil
- Checkpoint'e gömülü .957 değeri **mask mAP50** (tek IoU eşiği 0.5; box mAP50 .971). Eski rapordaki ~.93 "AP50"
  değerinin (brief'e göre; repo kaynaklarında yok) mask mı box mı olduğu bu gece doğrulanmadı (rapor okunmadı;
  Tarık'a sorulacak, Bölüm 10.4). Seçim metriğimiz **mask mAP50-95** (0.5-0.95 aralığındaki eşiklerin ortalaması);
  bu metrik ince maskelerde sınır hatasını çok daha sert cezalandırıyor. [H]'nin gömülü değerleri 0.957 (mAP50) ile
  0.441 (mAP50-95), yani aynı model için iki metrik 0.5 civarında ayrışıyor.
- Bu geceki mAP50 değerleri: seçilenler 0.8493 (TPE) ve 0.8028 (LLM+R); en yüksek değer 0.8645 (TPE t07, kesilmiş,
  seçilmedi). main_v1 re-validation'da mAP50 ortalama / en yüksek: TPE 0.8117 / 0.8185, LLM+R 0.8094 / 0.8210.
  Ne main_v1'in 83 denemesinden ne de bu gecenin 15 denemesinden hiçbiri val'de 0.90 mask mAP50'ye ulaşmadı (en
  yüksek değerler sırasıyla 0.8255 ve 0.8645).

### 5.4 Bu geceki kampanyadan (tek koşu; karşılaştırmaların çoğu karışık)
- **Çözünürlük:** en iyi 4 denemenin hepsi 640 px. Grup ortalamaları 512 px için 0.3007 (n=8), 640 px için 0.3341 (n=7),
  ama başka faktörler de değiştiği için karışık. 11m/0.003/default çiftinde 512/75 ep 0.3102, 640/50 ep 0.3426 (+0.032;
  epoch sayısı da farklı).
- **Uzun eğitim:** aynı 11n/640/0.001/heavy config'inde 20 ep 0.3168, 100 ep 0.3645 (+0.048, tek koşu ve tek çift; 0.04
  eşiğinin hemen üstü, ama iyimser: `best.pt` 100 epoch içindeki en iyi val epoch'u olduğundan uzun koşu aynı val
  setinde 5 kat daha fazla seçimden geçiyor). 100 epoch'luk koşu epoch 53'te zirve yaptı (0.3638) ve epoch 100'de
  0.3439'a indi. Ters yönde bir örnek: 11s/512/0.003/default'ta 75 ep 0.2951, 30 ep 0.3055. Bu sonuç DIAGNOSIS'in "20/30/40 epoch, 100 değil" önerisiyle
  kısmen çelişiyor, ama yalnız tek koşudan ve farklı bir modelden (YOLO11n, heavy) geliyor.
- **Model boyu:** tek temiz karşılaştırma 512/75/0.003/default: n 0.2957, s 0.2951, m 0.3102 (fark gürültü düzeyinde).
  640/100/0.001/heavy'de n 0.3645 (tamamlandı), m 0.3582 (67. epoch'ta kesildi). m'nin açık bir üstünlüğü görülmedi.
- **Augmentation:** temiz çift 11s/512/30/0.003: heavy 0.2861, default 0.3055 (+0.019 default lehine, gürültü içinde).
  TPE'nin en iyi 3 denemesi heavy kullandı. Grup ortalamaları çözünürlükle karışık.
- **lr0 0.01** (tarihsel değer): yalnız iki deneme (TPE t00 ve t01, ikisi de YOLOv8 ve 640), sonuçlar 0.3065 ve 0.2990.
  Fayda işareti yok; lrf 0.001 ve warmup_bias_lr 0.1 hiç denenmedi.
- **Genişletilmiş alan açığı kapattı mı?** Val'de en iyi değer 0.3645, main_v1'in en iyi seçiminden (0.3513) 0.013
  yüksek; bu fark gürültü içinde ve bütçe 4.5 kat, alan 8 kat büyük. [H] seviyesine (0.508) yaklaşılmadı.

### 5.5 Maliyet modeli
Gözlenen saniye/epoch değerleri 15 denemenin 11'inde pilotun +-4% içinde kaldı. 11m@640 için pilot yaklaşık %12 fazla
tahmin etti (78.9'a karşı gerçekte 70.0-70.4 s/epoch, ölçüme göre); muhtemel neden pilot sırasında çalışan CPU işleri
ve pil (Bölüm 8). 11n@640 heavy denemeleri pilottan %5-9 yavaş koştu (ölçüme göre: epoch süresi ortalamasıyla +5-7%,
medyanıyla +7.5-8.6%), ama pilot default profille ölçüldüğü için bu karşılaştırma karışık. TPE maliyet modelini
kullanmıyor; 4759.5 s kalmışken 11m@640 için 100 epoch (pilot tahmini ~7898 s) istemesinin
nedeni bu.

---

## 6. Agent davranışı (LLM+reflection, `llm_transcript.jsonl`)

32 LLM çağrısı yapıldı (25 karar, 7 reflection); 118,606 prompt ve 6,189 çıktı token'ı; 0 geçersiz aksiyon, 0 repair,
0 reflection hatası. Aksiyonlar: run_trial 13 (7'si kabul edildi, 6'sına nudge ile cevap verildi), get_trial_curve 6,
check_config 5, stop 1. Model qwen3.5:9b-q4_K_M, digest `56671c2ab938...`, temperature 0.7. Model, digest ve
decoding ayarları main_v1 ile aynı; farklar: max_turns_per_decision 8 (v1'de 6), iki yeni bayrak (6.1) ve YOLO11'i anan
görev cümlesi (Bölüm 8).

### 6.1 Curve kullanımı ve nudge
- İki bayrak yalnız bu kampanyada açık, v1'de kapalı: `diagnostics_in_state` her state mesajına son ve en iyi denemenin
  sayısal curve teşhisini ekliyor; `require_curve_before_run` kararın ilk `run_trial`'ına bir kez nudge ile cevap
  veriyor. Nudge en iyi denemeyi örnek olarak adıyla anıyor ve soruları kendisi soruyor ("was it still improving at its
  last epoch, did the validation loss rise?").
- 6 kararın (D1-D6) hepsinde ilk `run_trial` nudge aldı ve hemen ardından `get_trial_curve` geldi. Kendiliğinden hiç
  çağırmadı. 6 vakanın 6'sında okunan curve, nudge'ın örnek verdiği en iyi deneme oldu (t00, t01, t01, t03, t04, t04);
  heavy denemesi t02 gibi en iyi olmayan bir denemeye hiç bakmadı. D3'te bunun bir uyum davranışı olduğu açık:
  *"checking the curve is required by the protocol before running a new trial"*.
- main_v1'de 6 LLM aramasında `get_trial_curve` 0 kez çağrılmıştı. Yani curve kullanımı nudge sayesinde oldu; agent'ın
  bunu kendi başına yapacağını gösteren bir şey yok. Curve bilgisinin çoğu (en iyi epoch, son üçte birdeki kazanç, val
  loss artışı) DIAGNOSTICS bloğunda da vardı; hangi kaynağı kullandığını her zaman ayırt edemiyoruz.
- Curve'den sonra config 6 kararın 3'ünde değişti: D1'de 50 -> 75 epoch, D3'te 50 -> 75 epoch, D6'da n -> s (D6'daki
  değişikliğin nedeni curve değil maliyetti).

### 6.2 Somut gerekçe alıntıları (verbatim)
- D1 (t00 curve): *"t00's curve shows it peaked at epoch 11 (mAP=0.293) and then fluctuated around 0.28-0.29 ... The
  'still improving' flag in the summary was misleading"*. Doğru tespit: "still improving" sezgiseli 7 denemenin 6'sında
  "yes" dedi.
- D2 (t01 curve): *"t01 reached its peak at epoch 62 (0.3108) and declined slightly by epoch 75 (0.2817)"*. Doğru okuma.
- D3: *"finished at epoch 75 with a lower score (0.2817) because the validation loss rose slightly"*. Ardından epoch'u
  50'den 75'e çıkardı. Bu, t03 ile t01'i yalnız model boyunda farklı bir karşılaştırmaya çevirdi, ama gerekçe 400
  karakter sınırında yarıda kesildiği için tam gerekçe kayıtlı değil.
- D5 (t04 curve): *"still improving at epoch 50 ... gains in the last third were small (+0.0432) and there was a slight
  loss rise (0.119). This suggests diminishing returns"*. **Yanlış okuma:** t04'ün en iyi epoch'u son epoch'u (50/50)
  ve +0.0432 son üçte bir kazancı 7 denemenin en büyük ikincisi. D5 hipotezi buna rağmen "heavier models that showed
  earlier saturation" diyor.
- D6: *"t04 is still improving at epoch 50"*. Bu kez doğru okudu, ama kalan 698.2 s'ye hiçbir 11m/640 koşusu sığmıyordu.
- Val seg loss eğrilerinde sayısal sıçramalar var (ör. t03'te epoch 2'de 2,049,899.75, epoch 3'te 0.0).
  `val_loss_rise` son değer eksi minimum olduğundan, epoch 3'teki 0.0 minimumu t03'ün `val_loss_rise` değerini (2.654)
  anlamsız kılıyor. Agent bunlara hiç değinmedi.

### 6.3 Reflection dersleri (7 ders, verbatim), doğru ve yanlış olanlar
- L1 (t00): *"yolo11n-seg@512 with light aug is poor (~0.28 mAP). Need larger model or stronger aug."* t00 ile uyumlu,
  ama tek denemeye dayanıyor.
- L2 (t01): *"... heavy augmentation risks overfitting on small datasets."* **Dayanaksız:** o ana kadar hiç heavy
  denemesi yapılmamıştı.
- L3 (t02): *"Heavy augmentation on small datasets (<200 images) risks overfitting (t01 vs t02)."* **Üç yönden yanlış.**
  (a) Train 596 kare; 200 val sayısı. (b) t02 curve'ü overfitting değil eksik eğitim gösteriyor (en iyi epoch 26/30,
  son üçte bir kazancı +0.0162). (c) t01 ile t02 epoch sayısında da farklı (75'e 30).
- L4 (t03): *"yolo11m-seg ... outperforms yolo11s-seg (t03 vs t01)"*. Tek faktörlü bir karşılaştırma ama fark +0.015,
  yani gürültü düzeyinde. Dersin *"larger model capacity prevents overfitting"* kısmı dayanaksız: t03 de epoch 59'da
  zirve yapıp düştü.
- L5 (t04): *"640px outperforms 512px on thin cilia (t04 > t03). Prioritize resolution increase ..."* Fark +0.032, ama
  epoch sayısı da farklı (50'ye 75). Agent sonraki iki kararda bu dersi uygulamadı (6.5).
- L6 (t05) ve L7 (t06) kelimesi kelimesine aynı: *"... prioritize higher resolution (640px) and larger model capacity
  (yolo11m-seg) with default augmentation over heavy augmentation or shorter runs."* "Shorter runs" kısmı kendi
  verisiyle çelişiyor: t04 (50 ep) > t03 (75 ep) ve t06 (30 ep, 0.3055) > t01 (75 ep, 0.2951). L7, prompt'taki "Do not
  repeat a lesson" kuralına rağmen L6'yı tekrarlıyor. Hiçbir ders en iyi epoch'u veya curve'den okunan bir sayıyı
  anmıyor; L2'deki "plateau" t00'ın curve'üne atıf (D1 hipotezi: "the early plateau seen in t00"), L2-L4'teki
  "overfitting" iddiaları ise curve'lerle desteklenmiyor.
- Kullanılmayan tek faktörlü kanıt: default ile heavy arasında +0.019 (t06 ile t02) ve 30 ile 75 epoch arasında +0.010
  (t06 ile t01). TPE'nin en iyi denemeleri heavy kullandı; bu, agent'ın "heavy riskli" dersleriyle uyuşmuyor.

### 6.4 Hipotezler ve tahmin hataları
- Hipotez etiketleri: 4 yes, 2 no, 1 unclear. t06 "yes" etiketlendi, oysa "unclear" olmalıydı: hipotez, agent'ın
  henüz koşulmamış bir öneriye verdiği "t06" etiketine atıf yapıyor.
- Tahmin hataları (beklenen - gerçek, val mAP50-95): t00 +0.170, t01 +0.125, t02 +0.054, t03 +0.040, t04 -0.003,
  t05 +0.059, t06 +0.014. Ortalama +0.0657, MAE 0.0664; 7 tahminin 6'sı fazla yüksek. Tahmin ile gerçek arasında
  Spearman rho -0.56 (n=7, p=0.19). t01-t06 için "bir önceki denemenin skoru" naif tahmini daha iyi sonuç verirdi
  (MAE 0.0229; agent'ınki 0.0492). Tahminler koşu boyunca düştü: 0.45'ten 0.32'ye.
- main_v1 ile kıyas (aynı yöntem, LLM+R; `campaigns/main_v1/llm_reflection/r*/trials.jsonl`'dan yeniden hesaplandı):
  orada 15 tahminin 15'i fazla yüksekti, havuzlanmış ortalama hata +0.066 (MAE 0.066; makalenin Table IV'ündeki .070
  tekrar başına ortalama). Bu gece +0.066, 7'de 6: büyüklük ve yön aynı, iyileşme yok (tek koşu, 7 tahmin). Makaledeki
  "36'da 35" ve +0.108 LLM-R'yi de içeriyor (LLM-R tek başına +0.138); bu gece LLM-R koşulmadı.

### 6.5 Diğer hatalar
- **Trial-id kayması:** 7 kabul edilen `run_trial`'ın 4'ünde agent yanlış trial_id yazdı (D1 "t02", kayıtta t01;
  D3, D5, D6 da benzer). Bunun zararı büyük ölçüde yok, çünkü trial_id yalnız `get_trial_curve` için kullanılıyor; ama
  t06 hipotezindeki hatalı atıf buradan çıktı.
- **Kendi 640 dersini uygulamaması:** D5'te kalan 1529.6 s'ye 11m/640/20 (1408 s), 11s/640/50 (1341 s) ve 11n/640/75
  (1091 s) sığıyordu; agent 11n/512/75'i seçti. Bu deneme 0.2957 verdi ve kendi L1'iyle de çelişiyor. D6'da (698.2 s)
  11n/640/30 (441 s) ve 11s/640/20 (541 s) sığıyordu; agent yine 512'yi seçti.
- **D6'da maliyetleri yanlış söyledi:** *"approx 116s for 30 epochs at 512px"* (116 s aslında 10 epoch'un maliyeti, 30
  epoch 335 s) ve *"check_config said 386s for 30 epochs for 11s/512"* (böyle bir check yapılmamıştı; 386 s 20 epoch'un
  maliyeti, ardından gelen check_config 576.4 s döndü).
- **Erken durdu:** 138.0 s kalmışken şunu yazdı: *"even the smallest viable trial (yolo11n-seg @ 512px for 10 epochs)
  requires ~141s"*. Ama 141 s tablodaki yolov8n-seg/512/10 satırı; yolo11n-seg/512/10 aynı tabloda 116 s
  (116 + 18 s rezerv = 134 <= 138). Bir 10 epoch'luk nano denemesi daha sığıyordu, büyük olasılıkla düşük skorla.
- check_config 7 deneme kararının yalnız 3'ünde kullanıldı (%43; main_v1'de %56), oysa sistem prompt'u "Always check
  your candidate before run_trial" diyor. Karar başına LLM süresi 65.3 s (457.4 s / 7 deneme kararı, Table IV'teki
  tanım; stop kararı dahil 8 kararla 57.2 s; main_v1'de 25 s). D6 (6 karar çağrısı + t06 reflection'ı) 7 çağrı,
  115.8 s ve 32,688 prompt token'ı tuttu.
- Keşif dar kaldı: yalnız YOLO11 kullandı; 640 px'i bir kez denedi (t04, bütçenin %53.3'ü harcandıktan sonra); 7
  denemenin 6'sında lr0 0.003; 100 epoch ve YOLOv8 hiç koşulmadı. İki m denemesi bütçenin %64.3'ünü yedi.
- Küçük bir olgu hatası: D1'de default profilin "mosaic/mixup" eklediğini söyledi, ama default'ta mixup 0.0.

---

## 7. Görsel analiz (yalnız sayılar; görüntü içeriği yok)

Protokol: 200 val görüntüsünün tamamı, CPU, conf 0.25, NMS IoU 0.7, retina masks, Hungarian bire bir eşleştirme, IoU 0.5.
Bu teşhisler resmi mAP yerine geçmez. Boyut kovaları train GT alanlarının tercilleri (1005 instance): small < 690 px²,
medium 690-931.3 px², large >= 931.3 px². Val'de 242 small, 94 medium, 63 large GT var.
Kaynak: `results/exploratory_v1/visual_error_analysis/exploratory_val_summary.json`.

| Model (val mAP50-95) | P | R | F1 | TP/FP/FN | Pixel IoU micro | Pixel IoU ort. (GT dolu) | R small | R medium | R large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp LLM+R t04 (0.3426) | 0.7842 | 0.7193 | 0.7503 | 287/79/112 | 0.5430 | 0.5573 | 0.6033 | 0.8936 | 0.9048 |
| Exp TPE t05 (0.3645) | 0.7034 | 0.7845 | 0.7417 | 313/132/86 | 0.5620 | 0.6076 | 0.6942 | 0.9362 | 0.9048 |
| main_v1 `llm_reflection-r2` (0.3513) | 0.6856 | 0.7870 | 0.7328 | 314/144/85 | 0.5580 | 0.6039 | 0.7066 | 0.8830 | 0.9524 |
| main_v1 `tpe-r2` (0.3456) | 0.6921 | 0.7719 | 0.7299 | 308/137/91 | 0.5430 | 0.5866 | 0.6777 | 0.9149 | 0.9206 |
| [H] best_99, olası sızıntı (0.5076) | 0.8655 | 0.9674 | 0.9136 | 386/60/13 | 0.7198 | 0.7401 | 0.9545 | 0.9787 | 1.0000 |

- Exp LLM+R modeli temkinli: precision'ı en yüksek (sızıntısız modeller arasında), ama küçük objelerde recall'u en düşük
  (0.603). GT'si dolu 14 görüntüde hiç tahmin yok. Buna karşılık 6 boş GT görüntüsünün hiçbirinde yanlış tahmin yapmadı.
- Exp TPE modeli daha cömert: FP'si daha fazla (132), 6 boş GT görüntüsünün 4'ünde tahmin üretti, ama GT'si dolu her
  görüntüde en az bir tahmin yaptı.
- Asıl darboğaz küçük objeler: büyük objelerde recall bütün sızıntısız modellerde yaklaşık 0.90-0.95, küçüklerde
  0.60-0.71. Bu tablo, val objelerinin train'den küçük olmasıyla (5.1) uyumlu.
- 18 main_v1 seçiminin aralıkları (`main_v1_val_summary.json`): F1 0.6459-0.7789, pixel IoU micro 0.4838-0.5744, small
  recall 0.5331-0.7397. Yeni modeller bu aralığın içinde kalıyor.
- Dikkat: `exploratory_val_summary.json` içindeki `by_method` anahtarları (`llm_reflection`, `tpe`) main_v1'in r2
  seçimlerine ait; exploratory modeller yalnız `models.exp_llm_reflection` ve `models.exp_tpe` altında. İki görsel koşu
  4 ve 2 CPU thread'iyle yapıldı; ortak modellerin sayıları birebir aynı çıktı.
- Görseller: `~/cilia_private/visualizations/exploratory_val/` (contact sheet'ler: `contact_exp_llm_reflection.png`,
  `contact_exp_tpe.png`, `contact_best99_historical.png`, `contact_llm_reflection-r2.png`, `contact_tpe-r2.png` ve
  `index.html`). Hasta verisi: yalnız yetkili özel inceleme için.

---

## 8. Başarısız / kesilen denemeler ve olaylar

- **Başarısız deneme yok, reddedilen öneri yok.** `summary.json` içindeki `agent.rejected_or_failed_events = 1` yanlış
  etiketlenmiş bir sayaç: `events.jsonl` yalnız tek bir `searcher_stop` olayı içeriyor.
- **TPE t07 kesildi:** 11m/640/100 ep, 67. epoch'ta durdu. 4759.5 GPU-s ayrılmıştı, 4719.0 GPU-s harcandı; val 0.3582,
  en iyi epoch 44. Seçilmedi. Neden: TPE maliyet modeli kullanmıyor.
- **LLM erken durdu** ve 138.0 GPU-s'yi (bütçenin %1.3'ü) kullanmadı. Nedeni maliyet tablosunu yanlış okuması (6.5).
- **Pilot olayları:** pilot tamamen pilde koştu (protokol bundan söz etmiyor). Pilot (22:47:22),
  `EXPLORATORY_PROTOCOL.md`'nin commit'inden (e778ddf, 22:51:45) yaklaşık 4 dk, genişletilmiş alanı, YOLO11 desteğini
  ve görev cümlesini ekleyen b707476 commit'inden (22:48:49) ~1.5 dk önce başladı: pilot commit'lenmemiş ağaçla koştu
  ve o anki ağaç kaydedilmedi. Bütçe de e778ddf'de 9000'den 10800'e çıkarıldı. v1 pilotuyla ortak 4 hücre
  görselleştirme işi A başlamadan (22:54:21) önce bitti, ama 22:49:59'da başlayan teşhis CPU re-validation'ı
  (`val_selected`, 2 thread; Bölüm 3) ile çakıştı, yani temiz bir karşılaştırma değiller. Sonraki hücreler A ve bu
  işle çakıştı; 11m@640 tahmininin yaklaşık %12 yüksek çıkması (78.9'a karşı 70.0-70.4 s/epoch; Bölüm 5.5 ile aynı)
  en olası etkisi. Agent'ın maliyet tablosu D4'te hâlâ 78.9 gösteriyordu. v1 pilotuyla ortak hücrelerdeki sapmalar iki
  yöne de dağılıyor (+23.8% ile -14.8% arası); bu, tek yönlü bir yavaşlamadan çok tahminci gürültüsüne benziyor, ama
  bu hücreler de CPU işiyle çakıştığından kesin değil.
- **Güç ve uyku:** Mac kampanyadan önce yaklaşık 1 saat uykuda kaldı (pmset); bu sırada main_v1 görsel işi A'nın
  tekrarı ve teşhis re-validation'ı sürüyordu, kampanya ise henüz başlamamıştı. caffeinate ve AC kampanya başlamadan
  hemen önce devreye girdi; kampanya boyunca AC'de kaldı ve hiç uyku kaydı yok, yani kampanyanın tamamı AC'de ve
  uykusuz koştu.
- **Görsel işlerinin yeniden başlatılması:** görsel işi B'nin ilk denemesi 21 s sonra SIGTERM ile durduruldu (exit
  143, `run_b.time`); 0 koduyla bitmiş olan A da ardından baştan tekrarlandı (23:05:09) ve B onun arkasından koştu
  (`runs_ab.time`). Neden kayıtlarda yok. Galeriler bu ikinci koşudan geliyor (`main_v1_val` 00:12:57,
  `main_v1_val_all` 00:46:46).
- **LLM aramasıyla çakışan CPU işleri:** görsel işi B (00:12:58-00:46:47) ve teşhis amaçlı CPU validation'ları LLM'in
  t00, t01 denemeleriyle ve t02'nin ilk ~3 dakikasıyla çakıştı. Ölçülen yavaşlama +1.5-1.7% s/epoch; LLM'e fazladan
  yazılan süre en fazla ~35 GPU-s (%0.3). TPE koşusu sırasında böyle bir çakışma olmadı; bu küçük bir asimetri ve
  LLM aleyhine.
- **Post-process gecikmesi:** kampanya 06:18:35'te bitti, rapor çıktıları ise 06:45'te yazıldı. Yaklaşık 27 dakikalık
  bu boşluk, otomatik tetikleyicinin çalışmadığına ve sonradan elle çalıştırıldığına işaret ediyor, ama artifact'lerden
  doğrulanamıyor. `scripts/overnight_postprocess.sh` dosyasında commit'lenmemiş bir düzeltme var: tırnaklama hatası
  heredoc ile giderilmiş, ayrıca duyurulmamış bir öncelik değişikliği yapılmış (`taskpolicy -c background nice -n 10`
  yerine `nice -n 5`).
- **BBBC038 demo:** 06:45-06:51 arasında MPS'te koştu ve CPU post-process ile yaklaşık 2 dk çakıştı. Fingerprint'inde
  `dataset_id` "cilia_v1" yazıyor, ama veri hash'i (`4c7d2d5b...`) cilia hash'inden farklı; yani etiket yanlış, veri
  BBBC038 (537 train / 133 val, sınıf "nucleus"). Agent'ın görev cümlesi hâlâ cilia'yı tarif ediyor; bu yüzden demo
  dersleri "720x480 microscopy data" diyor. Stop gerekçesi yanlış (*"All combinations ... have now been exhausted"*;
  yalnız 4 config koştu, heavy hiç denenmedi, 300 GPU-s'den 77.9 s kaldı), ayrıca yarıda kesilmiş ve bozuk bir karakter
  içeriyor. Demo'nun
  t00 dersi ("increasing to default or heavy does not improve") tek denemeye dayanıyor. Demo'nun BBBC038 val skoru
  0.3494 tesadüfen main_v1 random'ın cilia val maksimumuna (0.3494) eşit; sunumda karıştırılmamalı.
- **Zararsız log satırı:** "Terminated: 15", launcher'ın kampanya normal biçimde bittikten sonra kendi watchdog alt
  kabuğunu sonlandırmasından geliyor. "deadline reached" mesajı basılmadı.
- **Protokolde yazmayan sapma:** agent'ın görev cümlesi "for a YOLOv8 instance segmentation model" ifadesinden "for an
  instance segmentation model (Ultralytics YOLOv8 or YOLO11, sizes n, s and m)" ifadesine değişti. Değişiklik koşudan
  önce config'e commit'lenmişti (b707476), ama `EXPLORATORY_PROTOCOL.md` "LLM ayarları main_v1 ile aynı" diyor ve bu
  değişikliği listelemiyor.
- **Kayıt (bookkeeping) sorunları:** (1) İki manifestin `config_sha256` alanı fiilen kullanılan exploratory dosyaları
  değil v1 dosyalarını (`configs/campaign.yaml`, `configs/search_space.yaml`) kaydediyor. Etkin değerler `space_version`,
  bütçe ve LLM alanlarında doğru. (2) TPE manifestinde `env.git_sha` 4d28284/dirty (süreç başındaki eski görüntü),
  `git` alanında ise 95b5eb2/clean. (3) `configs/exploratory/search_space.yaml` var olmayan
  `results/exploratory_v1/README.md` dosyasını gösteriyor. (4) "still improving" sezgiseli 7 denemenin 6'sına "yes"
  dedi, en iyi epoch'u erken olanlar dahil.
- **Kirli çalışma ağacı:** fingerprint `dev_campaign=true` (run id, config'deki campaign_id'den farklı), bu yüzden clean-tree
  kontrolü atlandı ve `git_dirty_at_creation=true`. Yine de `code_sha256` (`568d34ea...`) hem 4d28284'de hem HEAD'de
  `src/cilia_agent`'tan yeniden hesaplanan değere eşit, ve 4d28284..95b5eb2 arasında `src/` ile `configs/` değişmemiş.
  Yani koşan paket kodu commit'lenmiş koddu. O anda ağaçta tam olarak neyin kirli olduğu artık bulunamıyor.

---

## 9. Adalet ve sınırlar

- **1 tekrar, yalnız validation, keşifsel.** Fark 0.022 (TPE lehine), iki tek koşu arasındaki ~0.04 gürültü eşiğinin
  (farkın SD'si 0.020'nin iki katı) altında. Hiçbir yöntem üstün gösterilmiş değil. Yön main_v1'in test sonucuyla aynı
  (orada TPE test'te öndeydi), ama main_v1'in validation sonucunun tersi (orada LLM+R validation ortalamasında +0.003
  öndeydi: 0.3424'e karşı 0.3393). Tek koşu ve gürültü içinde olduğu için bu bir yön kanıtı değil.
- **main_v1 tablolarıyla karşılaştırılamaz:** bütçe 10,800 GPU-s'ye karşı 2,400, alan 864 config'e karşı 108, tekrar
  1'e karşı 3. Tüm değerler en iyi val seçimleri, dolayısıyla iyimser. Bu sonuçlar main_v1 tablolarına girmemeli.
- **Eşit olanlar:** aynı alan, aynı bütçe, aynı data split, aynı 24 sabit eğitim argümanı (batch 16, AdamW, patience 0,
  etkin AMP yok, MPS...), deneme seed'leri 1000+i, sampler seed 1000, COCO-pretrained ağırlıklar, paylaşılan geçmiş yok.
- **Eşit olmayanlar:** (a) agent'a ek yardım verildi: nudge, DIAGNOSTICS bloğu ve pilottan gelen maliyet modeli; TPE'de
  bunların hiçbiri yok. (b) Sıra sabit ve dengelenmemiş: önce LLM, sonra TPE. (c) LLM'in ilk denemeleri CPU işleriyle
  çakıştı (en fazla ~35 GPU-s). (d) Pilotun 11m@640 tahmini şişikti ve bunu yalnız agent kullanıyor.
- **Test:** bu gecenin modelleri test'te değerlendirilmedi ve değerlendirilmemeli. Test bir kez görüldü; yeni bir test
  değerlendirmesi ancak ayrı bir protokolle ve bağımsızlık iddiası olmadan tartışılabilir.

---

## 10. Sabah yapılacaklar (kararlar sizde)

1. **Exploratory bölüm makaleye girsin mi?** Taslak hazır: `paper/sections/exploratory_draft.tex` (yaklaşık 340 kelime
   ve bir tablo, `\label{sec:exploratory}`, `\label{tab:exploratory}`). Eklenecekse `results.tex` sonuna, Decision Trace
   bölümünden sonra `\input{sections/exploratory_draft}` yazılır. **Sayfa:** `main.pdf` şu an 8 sayfa (`main.log`);
   dersin sayfa sınırını kontrol edin, çünkü ekleme yaklaşık yarım sütun ve bir tablo getiriyor. Any-time figürü
   `paper/figures`'ta yok; taslak onu yalnız dosya yolu olarak (`results/exploratory_v1/figures/anytime.png`, git'e
   girebilen kopya) anıyor. Eklemeyecekseniz bölüm viva veya ek materyal için saklanabilir.
2. **Abstract ve sonuçtaki ana bulgu değişmesin.** Ama exploratory bölüm eklenirse abstract'taki "The agents never
   inspected a learning curve" ve sonuçtaki "never inspected a learning curve" ifadelerine "in the main study" kaydı
   eklenmeli (yalnız kapsam düzeltmesi); yoksa yeni bölümdeki 6 `get_trial_curve` çağrısıyla çelişir. Taslak, ana
   çalışmayla karşıtlığı kendi içinde söylüyor (ana çalışmada istek olmadan hiç çağrılmadı). Abstract ve sonucu ben
   değiştirmedim.
3. **Video ve viva'da söylenecekler:** "Keşifsel, tek tekrar, yalnız validation; TPE validation'da önde (main_v1'de
   validation'da değil, yalnız test'te öndeydi) ama fark gürültü içinde; agent curve aracını yalnız dürtülünce kullandı
   ve curve'ü doğru okuduğu da yanlış okuduğu da oldu; dersler kısmen yanlıştı; tahminler hâlâ fazla iyimser." Demo için yalnız BBBC038 galerisini gösterin. Panel #69'da
   (extreme_low) GT'de 1, tahminde 108 instance var: bu BBBC038'deki eksik bir etiket, açıklayın ya da atlayın. Demo
   metinlerinde "cilia, 720x480" geçtiğini önceden söyleyin. Cilia görüntüleri izin olmadan sunuma girmesin.
4. **Tarık ile doğrulanacaklar:** best_99.pt hangi koşuya ait ve eğitim kare listesi ne? Split kare bazlı mıydı kayıt
   bazlı mı? 796/200 bilgisi doğru mu? Rapordaki 0.36'nın ve ~.93 "AP50"nin metrik tipi (mask mı box mı) ne? Dış
   setteki model hangisi? "Sızıntıyla tutarlı, kanıt değil" ifadesine katılıyor mu? Özel galerileri gözle kontrol
   etsin.
5. **Git:** untracked dosyalar şunlar: `results/exploratory_v1/{summary.json,trials.csv,trials.md,best_weights.json,figures/,
   visual_error_analysis/exploratory_val_summary.json}`, bu özet, `paper/sections/exploratory_draft.tex`,
   `docs/figures/bbbc038_demo_contact.png` (public). Ayrıca commit'lenmemiş `scripts/overnight_postprocess.sh` değişikliği
   var (öncelik değişikliğini fark edin). Commit ve push kararı sizde. Push'tan önce `git status` ile hiçbir özel
   dosyanın (panel, `metrics_per_image.csv`, checkpoint) eklenmediğini kontrol edin.
6. **İsteğe bağlı küçük düzeltmeler (teslimden sonra da olur):** `EXPLORATORY_PROTOCOL.md`'ye görev cümlesi sapmasını
   (sona ekleyerek) not etmek; `rejected_or_failed_events` etiketi; manifestlerdeki `config_sha256`; README işaretçisi;
   "still improving" sezgiseli ve val loss sıçramaları; demo'nun `dataset_id` alanı. Bunlar main_v1'i etkilemiyor.
7. **Yapılmayacak:** exploratory modelleri test'te değerlendirmek ve bu gecenin val sayılarını ana tabloya taşımak.

---

## 11. Özel çıktı yolları (repo dışı; hasta verisi; GitHub'a, sunuma ve harici API'ye gitmez)

- `~/cilia_private/visualizations/main_v1_val/`: 18 main_v1 seçimi x 20 val görüntüsü; `index.html`,
  `contact_<yöntem>-r<k>.png`, `panels/`, `manifest.json`, `metrics_per_image.csv`.
- `~/cilia_private/visualizations/main_v1_val_all/`: 18 seçim x 200 val görüntüsü (metrikler ve contact sheet'ler).
- `~/cilia_private/visualizations/exploratory_val/`: yeni 2 model, main_v1 r2 seçimleri ve [H] best_99, 20 görüntü;
  `index.html`, contact sheet'ler, `panels/`.
- `~/cilia_private/visualizations/exploratory_val_all/`: aynı 5 model x 200 görüntü (metrikler).
- `~/cilia_private/visualizations/bbbc038_demo/`: **public BBBC038**, gösterilebilir (`index.html`, `contact_agent_best.png`).
- `~/cilia_private/visualizations/bbbc038_demo_check/`: public BBBC038, sentetik görselleştirici testi.
- `~/cilia_private/logs/`: `run_a.*`, `run_b.*`, `runs_ab.time` (görsel işlerinin logları ve süreleri).
- `~/cilia_private/diagnostics/`: teşhis CPU validation koşuları (`val_runs/`, `logs/`).
- `~/cilia_private/historical/best_99.pt`: tarihsel checkpoint, yalnız okundu.
- Repo içinde ama gitignore'da: `campaigns/overnight_exploratory_v1/` (731 MB: ağırlıklar, trace, loglar),
  `campaigns/_pilot/`, `campaigns/viva_20261220-034510/`.

---

## 12. Doğrulama

- **main_v1 dokunulmadı.** `git diff results-v1 -- results/main_v1 configs/campaign.yaml configs/search_space.yaml
  configs/fixed_train_args.yaml configs/augmentation_profiles.yaml configs/references.yaml` boş. `results/sensitivity_clean_test`,
  `results/pilot_costs.json` ve `results/data_summary.json` da değişmemiş. `campaigns/main_v1` ve `results/main_v1`
  altında `docs/EXPLORATORY_PROTOCOL.md`'den yeni hiçbir dosya yok. Etiketler: protocol-v1=901f1ec,
  selections-frozen=9f88fd9, results-v1=02248f6.
- **`docs/PROTOCOL.md` yalnız sona ekleme ile değişti:** results-v1'den bu yana 1 satır eklendi, 0 satır silindi
  (12-19 01:39 tarihli deviation-log satırı, bu geceden önce). Dosya bu gece düzenlenmedi.
- **Test dokunulmadı.** `scripts/visualize_predictions.py` (`check_split`) ve `scripts/diagnose_main_v1.py`
  (`guard_data_yaml`, `run_val`) test split'ini, test adlı yaml'ları ve test dizinlerini reddediyor. Eğitim
  `data.yaml`'ında test anahtarı yok. Manifestlerde yalnız train 596 / val 200 var, `split=val`. Teşhis çıktıları yalnız
  train/val kullanıyor ve bu gece test adlı hiçbir çıktı üretilmedi.
- **Gizlilik:** `results/exploratory_v1` altında görüntü kökü (stem) desenine uyan dosya adı, ev dizini yolu veya PNG
  içinde stem dizesi yok. `.gitignore`, `metrics_per_image.csv` ve `**/panels/` dosyalarını dışarıda tutuyor. Bu özet
  hiçbir görüntü adı, stem, kayıt kimliği veya hasta kimliği içermiyor.
- **Bu özeti yazan ajanın yaptıkları:** yalnız okuma yaptı. Tek istisna bu dosya ve `paper/sections/exploratory_draft.tex`
  yazımı. Eğitim, inference veya model yükleme yapmadı. Taslağın LaTeX derleme kontrolü yalnız repo dışında
  (`/tmp/verify_summary/`, IEEEtran ve `main.tex` preamble'ı) yapıldı: hata, overfull ve underfull box yok.
