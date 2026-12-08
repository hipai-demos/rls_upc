# Check: l1_branch1_0

| item | value |
|------|-------|
| data source | dsw_di1 |
| ref source | ref_out.hex |
| merge | none |

| ref count | 32 |
| res count | 32 |
| match | 32 |
| mismatch | 0 |
| extra | 0 |
| missing | 0 |
| match rate | 100.0% |

## head (first 5)
| idx | ref | res | note |
|-----|-----|--------|------|
| 0 | 0x000000fc | 0x000000fc | ✓ |
| 1 | 0x000000fd | 0x000000fd | ✓ |
| 2 | 0x000000fe | 0x000000fe | ✓ |
| 3 | 0x000000ff | 0x000000ff | ✓ |
| 4 | 0x00000100 | 0x00000100 | ✓ |

## tail (last 1)
| source | idx | value |
|--------|-----|-------|
| ref | 31 | 0x5555ffff |
| res | 31 | 0x5555ffff |

---
**RESULT: PASS**