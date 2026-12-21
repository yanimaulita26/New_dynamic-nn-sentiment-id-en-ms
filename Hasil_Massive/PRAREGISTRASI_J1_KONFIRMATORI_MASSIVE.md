# Pra-registrasi (versi 2): uji konfirmatori keandalan titik operasi (TSC) pada MASSIVE

**Ditetapkan:** 24 November 2026, SEBELUM pelatihan atau analisis apa pun pada data MASSIVE.
**Riwayat revisi:** versi 1 (5 seed) disusun lebih dulu pada hari yang sama. Analisis daya uji (bagian 6) menunjukkan 5 seed tidak cukup, sehingga versi 2 menaikkan jumlah seed menjadi 10 dan syarat pengaman menjadi 8 dari 10 seed. Perubahan dibuat SEBELUM ada data MASSIVE yang dilatih atau dilihat. Bila versi 1 sudah Anda simpan atau commit, simpan versi 2 sebagai revisi bertanggal; jangan menghapus versi 1.
**Penyusun:** Yani Maulita (peneliti) dengan bantuan Claude (analisis dan implementasi).
**Proyek:** disertasi "Klasifikasi Teks Multibahasa Menggunakan Dynamic Neural Network (Studi pada Data Berbahasa Indonesia, Inggris, dan Melayu)", Jurnal 1.

## 1. Status bukti (jujur)
- Hipotesis di bawah **berasal dari data sentimen (Tier 1 sampai 3, dilihat pada 24 November 2026)**. Pada data itu sifatnya **eksploratif**: pada mBERT sentimen, early exit biasa (EE) menghemat rata-rata 10,8% pada Indonesia dengan simpangan baku 24,2 poin antar seed dan hanya 1 dari 5 seed mencapai hemat 25%, sedangkan TSC (EE2c) menghemat 39,5% dengan simpangan baku 7,1 poin dan 5 dari 5 seed. Aturan keputusan yang ditetapkan sebelumnya untuk sentimen (TSC atau APC-Exit mengungguli EE sedikitnya 5 poin FLOPs pada Melayu dan pada Indonesia atau Inggris) **tidak terpenuhi** untuk mBERT CLS.
- MASSIVE belum dilatih dan belum dianalisis oleh peneliti maupun Claude. Uji ini adalah **uji konfirmatori pertama** untuk hipotesis keandalan.

## 2. Rancangan (tidak boleh diubah setelah data dilihat)
- Data: MASSIVE 1.1, klasifikasi skenario (18 kelas), id-ID, en-US, ms-MY. Latih: 3000 ujaran per bahasa (id sama antar bahasa, seed 42). **Validasi dikecilkan** menjadi 76 (ID), 76 (EN), 294 (MS) ujaran, mengikuti ukuran validasi sentimen, supaya kondisi yang diuji (validasi kecil) sama. Uji: pembagian resmi penuh (2974 per bahasa).
- Model: mBERT, pooling CLS. Seed: 42, 123, 2024, 7, 99, 2025, 31, 64, 128, 256 (sepuluh, tidak ditambah dan tidak dikurangi). Semua hiperparameter, ambang, dan kriteria sama dengan Tier 1 sentimen (toleransi pemilihan 1 poin pada validasi; hemat FLOPs minimal 25%; non-inferioritas batas bawah CI95 sedikitnya -3 poin).
- Keluarga: **BASE** = EE-entropi (early exit biasa), **TSC** = EE2c-entropi (dua tahap + kalibrasi suhu), **APC** = EEqc-entropi (APC-Exit + kalibrasi suhu). Hanya varian entropi dipakai untuk H1.
- **Sukses** pada (seed s, bahasa L, keluarga F): pada titik operasi yang dipilih di validasi untuk F pada seed s, (a) hemat FLOPs >= 25% DAN (b) selisih akurasi uji terhadap model penuh pada seed yang sama >= -3,0 poin.

## 3. Hipotesis
**H1 (utama, satu-satunya uji yang diberi alpha 0,05).** TSC lebih andal daripada BASE. Satuan: pasangan (seed, bahasa), 30 pasangan. Misalkan a = jumlah pasangan di mana TSC sukses dan BASE gagal, b = kebalikannya. Statistik: uji tanda eksak satu sisi, p = P(Binomial(a+b, 0,5) >= a). **H1 didukung bila p < 0,05 DAN pada sedikitnya 8 dari 10 seed jumlah sukses TSC (di tiga bahasa) >= jumlah sukses BASE.** Pasangan tidak sepenuhnya independen (satu model gabungan per seed; bahasa adalah terjemahan paralel), sehingga p bersifat indikatif; syarat tingkat-seed ditambahkan sebagai pengaman. Bila BASE sukses pada seluruh 30 pasangan, H1 tidak dapat didukung (efek langit-langit) dan itu dilaporkan.

**H2 (sekunder, tanpa klaim signifikansi).** Akurasi tidak dikorbankan: TSC memenuhi kriteria E1 (hemat rata-rata >= 25% dan batas bawah CI95 >= -3 poin) pada Melayu dan pada Indonesia atau Inggris.

**H3 (sekunder).** Arsitektur menambah di atas TSC: APC memenuhi kriteria E1 dan menghemat sedikitnya 5 poin lebih banyak daripada TSC, pada Melayu dan pada Indonesia atau Inggris.

**H4 (sekunder; klaim utama awal yang gagal pada sentimen).** TSC dan APC masing-masing menghemat sedikitnya 5 poin lebih banyak daripada BASE sambil memenuhi kriteria E1, pada Melayu dan pada Indonesia atau Inggris.

Deskriptif tanpa klaim: laju sukses, rata-rata dan simpangan baku hemat per keluarga dan bahasa, serta varian patience.

## 4. Aturan interpretasi
- **H1 didukung:** boleh ditulis bahwa TSC meningkatkan keandalan pemilihan titik operasi dengan validasi kecil, dikonfirmasi pada tugas kedua. Klaim lain (penghematan lebih besar dari EE, manfaat arsitektur) hanya boleh ditulis bila H3 atau H4 terpenuhi.
- **H1 tidak didukung:** temuan keandalan pada sentimen dilaporkan sebagai eksploratif yang tidak tereplikasi, dan tidak dijadikan kontribusi.
- Konfigurasi atau seed yang gagal dilaporkan; tidak ada seed yang dibuang atau ditambah. Konfigurasi hanya diulang untuk galat teknis yang dicatat di `master_log.txt`.
- Tidak ada perubahan hiperparameter, kriteria, ukuran validasi, atau definisi sukses setelah data dilihat. Analisis tambahan boleh dilakukan tetapi wajib diberi label eksploratif.

## 5. Keterbatasan yang sudah diketahui
- MASSIVE adalah data paralel: Indonesia dan Melayu adalah terjemahan dari teks sumber yang sama, sehingga tiga bahasa bukan bukti independen.
- Tugasnya berbeda dari sentimen (18 kelas, ujaran asisten virtual). Pengecilan validasi bersifat buatan dan dipilih untuk meniru kondisi sentimen.
- Sepuluh seed memberi daya yang memadai hanya bila efeknya sebesar pada sentimen (lihat bagian 6); hasil tidak signifikan tidak berarti tidak ada efek.
- Hasil ini tidak menguji latensi.

## 6. Analisis daya uji (dibuat sebelum data MASSIVE; simulasi Monte Carlo, 20.000 ulangan, pasangan dianggap independen)
Peluang H1 didukung bila probabilitas sukses sebenarnya per pasangan adalah (BASE, TSC). Pada sentimen teramati sekitar (0,67; 1,00).

| Seed | BASE 0,67 / TSC 1,00 | 0,67 / 0,95 | 0,67 / 0,90 | 0,50 / 0,90 | tanpa efek (0,67 / 0,67) |
|---|---|---|---|---|---|
| 5 | 0,58 | 0,38 | 0,24 | 0,64 | 0,02 |
| 8 | 0,94 | 0,70 | 0,46 | 0,88 | 0,03 |
| **10 (dipakai)** | **0,99** | **0,82** | **0,59** | **0,95** | **0,03** |

Artinya: bila efek pada MASSIVE sekuat pada sentimen, uji ini hampir pasti mendeteksinya; bila efeknya separuh, peluangnya sekitar 6 dari 10; bila tidak ada efek, peluang positif palsu sekitar 3%. Hasil negatif pada efek kecil tidak membuktikan ketiadaan efek.
