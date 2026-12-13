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

static void cache_snapshot(const RabbitModel *m,
                           uint64_t *hits, uint64_t *misses, uint64_t *inserts,
                           uint64_t *evictions, uint64_t *bytes_copied) {
    rabbit_cache_stats_ex(m ? m->cache : NULL, hits, misses, inserts,
                          evictions, bytes_copied, NULL, NULL);
}

static int cmd_probe(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "hi";

    for (int i = 2; i < argc; i++) {
        if ((strcmp(argv[i], "--model") == 0) && i + 1 < argc)
            model_path = argv[++i];
        else if ((strcmp(argv[i], "--prompt") == 0) && i + 1 < argc)
            prompt = argv[++i];
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }
    if (!model_path) {
        fprintf(stderr, "error: --model required\n");
        return 1;
    }

    RabbitModel *m = rabbit_load(model_path);
    if (!m) return 1;

    int dim = m->hidden_dim;
    float *h = (float *)rabbit_xcalloc((size_t)dim, sizeof(float));

    if (rabbit_ref_forward(m, prompt, h) != 0) {
        fprintf(stderr, "error: ref_forward failed\n");
        free(h);
        rabbit_free(m);
        return 1;
    }

    double sum = 0.0, l1 = 0.0, l2 = 0.0;
    for (int i = 0; i < dim; i++) {
        sum += h[i];
        l1 += fabs((double)h[i]);
        l2 += (double)h[i] * (double)h[i];
    }
    l2 = sqrt(l2);

    printf("PROBE prompt=%s dim=%d sum=%.8f l1=%.8f l2=%.8f first8=", prompt, dim, sum, l1, l2);
    for (int i = 0; i < dim && i < 8; i++) {
        if (i) printf(",");
        printf("%.8f", h[i]);
    }
    printf("\n");

    free(h);
    rabbit_free(m);
    return 0;
}
