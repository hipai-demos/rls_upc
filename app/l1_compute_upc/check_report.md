# Check: l1_compute_upc

| item | value |
|------|-------|
| data source | dsw_di0, upt1_dsw_di0, upt2_dsw_di0, upt3_dsw_di0 |
| ref source | ref_out.hex |
| merge | or |

| ref count | 16 |
| res count | 16 |
| match | 16 |
| mismatch | 0 |
| extra | 0 |
| missing | 0 |
| match rate | 100.0% |

## head (first 5)
| idx | ref | res | note |
|-----|-----|--------|------|
| 0 | 0x56881234 | 0x56881234 | ? |
| 1 | 0x56891234 | 0x56891234 | ? |
| 2 | 0x568a1234 | 0x568a1234 | ? |
| 3 | 0x568b1234 | 0x568b1234 | ? |
| 4 | 0x568c1234 | 0x568c1234 | ? |

## tail (last 1)
| source | idx | value |
|--------|-----|-------|
| ref | 15 | 0x56971234 |
| res | 15 | 0x56971234 |

---
**RESULT: PASS**