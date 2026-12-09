#ifndef ALU_RTL_INTERNAL_H
#define ALU_RTL_INTERNAL_H
#include "alu_model.h"
void rtl_round_pack(int rm, int sign, int exp_work, uint64_t sig_work, int sticky, alu_w32 *o);
#endif
