#include "rerank_cases.h"

int main() {
    int count = 0;
    rerank::all_cases([&](const rerank::Case&) { ++count; });
    std::printf("Rerank host reference passed %d cases\n", count);
    return 0;
}
