#include "assistant_loss.h"
#include <stdio.h>

int main(void) {
    uint16_t ids[]={4,5,6,7,TOK_EOS_ID};
    float x[32]={0};
    for(int i=0;i<16;i++) x[i]=1000.0f;
    float loss=assistant_loss(x,ids,5,3,8);
    if(!isfinite(loss) || fabsf(loss-logf(8))>1e-5f) return 1;
    for(int i=0;i<16;i++) if(x[i]!=0) return 2;
    for(int i=16;i<32;i++) {
        float expected=(i==23 || i==24+TOK_EOS_ID)?-0.4375f:0.0625f;
        if(!isfinite(x[i]) || fabsf(x[i]-expected)>1e-5f) return 3;
    }
    ids[4]=5;
    if(!isnan(assistant_loss(x,ids,5,3,8))) return 4;
    puts("Assistant loss, prompt mask and EOS gradients passed");
    return 0;
}
