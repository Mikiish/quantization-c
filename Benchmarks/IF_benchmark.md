**Hardware :**
Architecture :                              x86_64
  Mode(s) opératoire(s) des processeurs :   32-bit, 64-bit
  Tailles des adresses:                     39 bits physical, 48 bits virtual
  Boutisme :                                Little Endian
Processeur(s) :                             6
  Liste de processeur(s) en ligne :         0-5
Identifiant constructeur :                  GenuineIntel
  Nom de modèle :                           Intel(R) Core(TM) i5-8400 CPU @ 2.80
                                            GHz
    Famille de processeur :                 6
    Modèle :                                158


**Benchmark :**
Random seed: 2459189046

=== FP32 ===

Direct multiplication:
Benchmark Results:
  Min Time: 21.786958 ms
  Max Time: 26.465769 ms
  Mean Time: 22.697424 ms
  Median Time: 22.423059 ms
  Stddev Time: 1.233707 ms
  Checksum: 131446.409230

INT8 / INT32 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 1.630296707153320
  MSE: 0.116416330478703
  Relative Error: 0.015075146375375
Benchmark Results:
  Min Time: 24.348285 ms
  Max Time: 25.769532 ms
  Mean Time: 24.845898 ms
  Median Time: 24.882167 ms
  Stddev Time: 0.393145 ms
  Checksum: 131535.666859

INT16 / INT64 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 0.005886077880859
  MSE: 0.000001745432616
  Relative Error: 0.000058372208945
Benchmark Results:
  Min Time: 43.474090 ms
  Max Time: 48.718691 ms
  Mean Time: 44.891017 ms
  Median Time: 44.718553 ms
  Stddev Time: 1.314297 ms
  Checksum: 131440.880924
INT 8 Speedup: 0.90x
INT16 Speedup: 0.50x

=== FP64 ===

Direct multiplication:
Benchmark Results:
  Min Time: 61.376247 ms
  Max Time: 124.379315 ms
  Mean Time: 76.729891 ms
  Median Time: 72.485562 ms
  Stddev Time: 17.943546 ms
  Checksum: 131446.374583

INT8 / INT32 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 1.630302876617645
  MSE: 0.116416384390348
  Relative Error: 0.015075149868037
Benchmark Results:
  Min Time: 24.551073 ms
  Max Time: 26.454762 ms
  Mean Time: 25.495879 ms
  Median Time: 25.361657 ms
  Stddev Time: 0.545888 ms
  Checksum: 131535.685446

INT16 / INT64 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 0.005852321376384
  MSE: 0.000001744869338
  Relative Error: 0.000058362789389
Benchmark Results:
  Min Time: 43.855904 ms
  Max Time: 49.070915 ms
  Mean Time: 45.615045 ms
  Median Time: 45.082934 ms
  Stddev Time: 1.495739 ms
  Checksum: 131439.973469
INT 8 Speedup: 2.86x
INT16 Speedup: 1.61x

=== FP80 ===

Direct multiplication:
Benchmark Results:
  Min Time: 379.082170 ms
  Max Time: 488.816221 ms
  Mean Time: 423.820330 ms
  Median Time: 418.922918 ms
  Stddev Time: 29.977551 ms
  Checksum: 131446.374583

INT8 / INT32 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 1.630302876617671
  MSE: 0.116416384390348
  Relative Error: 0.015075149868037
Benchmark Results:
  Min Time: 33.983697 ms
  Max Time: 38.723906 ms
  Mean Time: 35.469987 ms
  Median Time: 35.223737 ms
  Stddev Time: 1.186831 ms
  Checksum: 131535.685446

INT16 / INT64 Quantized multiplication:
Error metrics for quantized matrix multiplication:
  Max Error: 0.005852321376395
  MSE: 0.000001744869338
  Relative Error: 0.000058362789389
Benchmark Results:
  Min Time: 51.761046 ms
  Max Time: 54.939174 ms
  Mean Time: 52.702990 ms
  Median Time: 52.474647 ms
  Stddev Time: 0.854485 ms
  Checksum: 131439.973469
INT 8 Speedup: 11.89x
INT16 Speedup: 7.98x

=== Precision Comparison ===
FP32 relative error: 0.00000040965064716026
FP64 relative error: 0.00000000000000076203