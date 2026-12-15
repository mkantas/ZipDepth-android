# ZipDepth Android (ONNX Runtime)

ZipDepth'i telefonda **offline** çalıştıran Android uygulaması.
Modeller APK'nın **içinde** — telefonda internet/indirme gerekmez.

## Hızlı başlangıç (telefon)

```powershell
# USB hata ayıklama açıkken
& "C:\Users\mkant\AppData\Local\Android\Sdk\platform-tools\adb.exe" install -r `
  "app\build\outputs\apk\debug\app-arm64-v8a-debug.apk"
```

APK'yı telefona kopyalayıp "bilinmeyen kaynaklara izin ver" ile de kurabilirsiniz.

## APK çıktıları

| Dosya | Boyut | Hedef |
|---|---|---|
| `app-arm64-v8a-debug.apk` | ~60 MB | Telefonlar (önerilen) |
| `app-x86_64-debug.apk` | ~62 MB | Emülatör |

> Derlemeden önce `clean` çalıştırın; aksi halde AGP eski APK'daki artık baytları
> koruyup dosyayı şişirebilir: `gradle clean assembleDebug`.

> Not: Bu makinede Android emülatörü (API 36.1 x86_64) sistem servisleri
> çöktüğü için açılamadı; uygulama gerçek cihazda doğrulanmalı.

## Neden 1 FPS alıyordum? Neler değişti?

Eski sürüm 384×384 modeli kullanıyordu ve her karede `ImageProxy.toBitmap()`
ile tam çözünürlüklü bitmap oluşturup yeniden ölçekliyordu. Yapılan değişiklikler:

1. **192/256 giriş** — FLOPs 384'e göre 4× / 2.25× daha az (en büyük kazanç).
2. **INT8 (QDQ) model** — 6.2 MB, XNNPACK'te float'a göre belirgin hızlı.
3. **Bitmap yok**: kare `ImageProxy`'nin RGBA8888 tamponundan doğrudan,
   bilinear örnekleniyor; tamponlar yeniden kullanılıyor (GC yok).
4. **XNNPACK** execution provider + `STRATEGY_KEEP_ONLY_LATEST`, tek iş parçacığı
   analiz döngüsü, `busy` kilidi (kuyruk birikmesi yok).
5. Kamera analizi 640×480, önizleme ayrı akışta.

Uygulamada üstteki yazı canlı olarak `FPS | ön işleme | çıkarım | renklendirme`
sürelerini gösterir. Hangi aşamanın yavaş olduğunu oradan görürsünüz.

### Siyah kenar (letterbox) yerine gerilme

Modelin referans ön işlemesi en-boy oranını koruyup kısa kenarı `input_size`
yapıyor. Telefonda köşe kare olduğu için iki seçenek vardı: siyah kenar
doldurma veya germe. Aynı fotoğraf üzerinde PyTorch referansına karşı ölçüm:

| Ön işleme | Korelasyon | Ortalama fark |
|---|---|---|
| Siyah kenar (letterbox) | 0.81 | 0.147 |
| **Ger(me) → S×S** | **0.96** | **0.076** |

Bu yüzden uygulama kareyi doğrudan S×S'e geriyor; hem daha doğru hem daha hızlı.


## Model seçenekleri (uygulama içi menü)

| Menü | Dosya | Boyut | Giriş | Beklenen (orta telefon) |
|---|---|---|---|---|
| Hızlı 192 INT8 | `model192_int8.onnx` | 6.2 MB | 192² | ~10-15 FPS |
| Ultra 160 INT8 | `model160_int8.onnx` | 6.2 MB | 160² | ~15-20 FPS (en yüksek) |
| Dengeli 256 INT8 | `model256_int8.onnx` | 6.2 MB | 256² | ~7-10 FPS |
| Yüksek 256 FP32 | `model256.onnx` | 23.7 MB | 256² | en doğru, daha yavaş |

Backend menüsü: `CPU (XNNPACK)` veya `NNAPI (FP16)`.

> INT8 (QDQ) modeller XNNPACK tarafından reddedilebiliyor
> (`graph has unsupported quantized type`). Bu yüzden INT8 modellerde XNNPACK
> atlanır ve doğrudan ORT CPU EP (QLinear çekirdekleri) kullanılır. Oturum
> açılamazsa sırayla `NNAPI → CPU` denenir, o da olmazsa FP32 modele düşülür.
> Üstteki yazı hangi backend'in aktif olduğunu gösterir (`CPU`, `NNAPI (FP16)`,
> `CPU (yedek)` gibi).

## Uygulama ne yapıyor

- CameraX → kareye ger → ONNX Runtime inference
- Depth haritası kamera görüntüsünün üzerine bindirilir (şeffaflık kaydırıcısı)
- Ekrana dokununca o noktanın depth değeri okunur (crosshair + değer)
- Üst bant: FPS, aşama süreleri, aktif backend

## Yeniden export (PC tarafı)

```bash
python scripts/export.py --ckpt checkpoints/zipdepth_base_npu.pth --format onnx \
    --height 192 --width 192 --npu --output output/zd_192.onnx

# tek dosyaya çevir (external data yok)
python -c "import onnx; m=onnx.load('output/zd_192.onnx', load_external_data=True); \
onnx.save(m,'output/zd_192_single.onnx', save_as_external_data=False)"

# INT8 (kalibrasyonlu)
python scripts/quantize_static.py --src output/zd_192_single.onnx \
    --out output/zd_192_int8.onnx --size 192
```

Sonra dosyayı `app/src/main/assets/` altına kopyalayıp `MainActivity.kt` içindeki
`models` listesine ekleyin.

## Ölçüm/limitler

- ZipDepth **göreli** depth verir; metre için kalibrasyon gerekir
  (PC tarafı `scripts/webcam.py`).
- Gerçek metrik mesafe için UniDepth V2 gerekir; telefonda ağırdır (yüzlerce MB).
- NNAPI her op'u desteklemeyebilir; ORT desteklenmeyen kısımları CPU'ya düşürür
  (`adb logcat | Select-String "ORT"`).

## Dosya yapısı

```
android/
  app/src/main/assets/
    model192_int8.onnx   # 192² INT8
    model256_int8.onnx   # 256² INT8
    model256.onnx        # 256² FP32
  app/src/main/java/com/example/zipdepth/
    MainActivity.kt      # kamera + analiz döngüsü + menü
    DepthEstimator.kt    # ORT oturumu, letterbox ön işleme, inference
    DepthRenderer.kt     # renklendirme (LUT)
    CrosshairView.kt     # seçili nokta göstergesi
  app/src/main/res/layout/activity_main.xml
```
