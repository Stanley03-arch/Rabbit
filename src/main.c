#define _POSIX_C_SOURCE 200809L
#include "rabbit.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Rabbit %s — local MoE inference for constrained hardware\n"
        "\n"
        "Usage:\n"
        "  %s version\n"
        "  %s chat     --model <path> [options]\n"
        "  %s probe    --model <path> [--prompt text]\n"
        "  %s probe-v2 --model <path> [--prompt text] [--tokens n] [--tokenizer path]\n"
        "  %s stats    --model <path>\n"
        "  %s bench    --model <path> [options]\n"
        "  %s warm     --model <path> [options]\n"
        "\n"
        "Options:\n"
        "  --model <path>       Path to .rabbit model\n"
        "  --tokenizer <path>   BPE tokenizer (.tok / RBTTOK01)\n"
        "  --vocab <path>       Simple word vocabulary file\n"
        "  --tokens <n>         Maximum new tokens (default: 64 for chat, 32 for probe/bench)\n"
        "  --temp <f>           Sampling temperature (default: 0.85)\n"
        "  --top-p <f>          Nucleus sampling (default: 1.0 = off)\n"
        "  --seed <n>           RNG seed for reproducible chat (default: time / RABBIT_SEED)\n"
        "  --prompt <text>      Prompt for probe / bench / warm (default: hi)\n"
        "  --runs <n>           Number of timed runs for bench (default: 5)\n"
        "  --json               Machine-readable JSON output (bench)\n"
        "  -h, --help           Show this help\n"
        "\n"
        "Examples:\n"
        "  make && make test-model\n"
        "  ./rabbit chat --model models/tiny-test.rabbit --tokens 32 --top-p 0.9 --seed 42\n"
        "  ./rabbit stats --model models/tiny-test.rabbit\n"
        "  ./rabbit warm  --model models/ref-v2.rabbit --tokens 16\n"
        "  ./rabbit bench --model models/ref-v2.rabbit --tokens 16 --runs 10 --json\n"
        "  ./rabbit probe-v2 --model models/mixtral-micro.rabbit --prompt hi --tokens 8\n",
        rabbit_version(), prog, prog, prog, prog, prog, prog, prog);
}

static void try_load_tokenizer(const char *tok_path, const char *vocab_path) {
    if (tok_path) {
        if (rabbit_tokenizer_load_bpe(tok_path) == 0) {
            fprintf(stderr, "tokenizer: BPE loaded (%d tokens)\n", rabbit_tokenizer_vocab());
            return;
        }
        fprintf(stderr, "warning: could not load BPE %s\n", tok_path);
    }
    if (vocab_path) {
        if (rabbit_tokenizer_load_vocab(vocab_path) == 0) {
            fprintf(stderr, "tokenizer: word vocab loaded (%d)\n", rabbit_tokenizer_vocab());
            return;
        }
        fprintf(stderr, "warning: could not load vocab %s (byte mode)\n", vocab_path);
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
