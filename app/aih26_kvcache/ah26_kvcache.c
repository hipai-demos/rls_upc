#include <stdint.h>
#include <stdio.h>
/* Integer hard-attention first image. Q={1,0} K={{1,0},{0,1}} V={{2,4},{6,8}} -> O={2,4} */
static int32_t dot2(const int32_t *a, const int32_t *b){return a[0]*b[0]+a[1]*b[1];}
int main(void){
  const int32_t Q[2]={1,0}; const int32_t K[2][2]={{1,0},{0,1}}; const int32_t V[2][2]={{2,4},{6,8}};
  int32_t s0=dot2(Q,K[0]), s1=dot2(Q,K[1]); int idx=(s1>s0)?1:0;
  int32_t O0=V[idx][0], O1=V[idx][1];
  printf("O=%d,%d\n",O0,O1);
  if(O0!=2||O1!=4){printf("FAIL\n"); return 1;}
  printf("PASS\n"); return 0;
}
