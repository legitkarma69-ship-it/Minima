#ifndef MINIMA_ASSISTANT_LOSS_H
#define MINIMA_ASSISTANT_LOSS_H
#include "backward.h"
#include "tokenizer.h"
#include <math.h>
#include <string.h>

/* One example for each assistant turn. Context still participates in
   attention. Only the current reply and final EOS contribute direct loss. */
static inline float assistant_loss(float* logits, const uint16_t* ids,
    int count, int prefix, int vocab) {
    if (!logits || !ids || prefix < 1 || count < 3 || prefix > count-2 ||
        vocab <= TOK_EOS_ID || ids[count-1] != TOK_EOS_ID) return NAN;
    const size_t skip = (size_t)(prefix-1)*vocab;
    memset(logits, 0, skip*sizeof(float));
    return loss_cross_entropy(logits+skip, ids+prefix, logits+skip, 1,
        count-prefix, vocab);
}
#endif
