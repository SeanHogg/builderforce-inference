#!/usr/bin/env bash
# cpuid-bits.sh: one line with the CPUID bits that choose how weights are stored on x86_64
# (crates/bfi-core/src/simd/x86/grouped.rs). A hypervisor can hide them, so two machines with
# one model name can run different kernels: a speed is only quoted with this line beside it.
set -euo pipefail
[ "$(uname -m)" = x86_64 ] || { echo "not x86_64"; exit 0; }
dir=$(mktemp -d)
cat > "$dir/bits.c" <<'C'
#include <cpuid.h>
#include <stdio.h>
int main(void) {
    unsigned a, b, c, d, last;
    __cpuid(0, a, b, c, d);
    printf("vendor %.4s%.4s%.4s", (char *)&b, (char *)&d, (char *)&c);
    __cpuid(0x80000000, last, b, c, d);
    if (last >= 0x8000001a) {
        __cpuid(0x8000001a, a, b, c, d);
        printf(", widths eax %08x", a);
    } else {
        printf(", no widths leaf");
    }
    __cpuid_count(7, 0, a, b, c, d);
    printf(", leaf 7 edx %08x (amx_int8 %u), leaf 7 ecx %08x (avx512_vnni %u)\n", d, d >> 25 & 1, c, c >> 11 & 1);
}
C
gcc -o "$dir/bits" "$dir/bits.c"
"$dir/bits"
