// Older Brilliance updaters require this path. Never forward arguments or start another process.
#include <cstdio>

int main() {
    std::fputs("Brilliance Desktop includes Memory, Tutorial and scheduling. "
               "This compatibility file is not the Goose CLI.\n", stderr);
    return 1;
}
