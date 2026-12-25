/* SPDX-License-Identifier: Apache-2.0
 * Vid2SfM.app/Contents/MacOS/vid2sfm: starts the Python that is inside the app, in this same process, so that
 * macOS shows the app's own name in the Dock and the menu bar.
 */
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    char raw[PATH_MAX], self[PATH_MAX], home[PATH_MAX], lib[PATH_MAX];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, self)) {
        fputs("vid2sfm: cannot find the program's own path\n", stderr);
        return 1;
    }
    char *slash = strrchr(self, '/');                 /* .../Contents/MacOS/vid2sfm */
    if (slash) *slash = 0;
    slash = strrchr(self, '/');                       /* .../Contents/MacOS */
    if (slash) *slash = 0;
    snprintf(home, sizeof home, "%s/Resources/python", self);
    snprintf(lib, sizeof lib, "%s/lib/libpython3.12.dylib", home);

    setenv("PYTHONHOME", home, 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);        /* writing into the signed app would break its seal */
    unsetenv("PYTHONPATH");
    unsetenv("PYTHONSTARTUP");
    unsetenv("PYTHONEXECUTABLE");

    void *python = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
    if (!python) {
        fprintf(stderr, "vid2sfm: %s\n", dlerror());
        return 1;
    }
    int (*run)(int, char **) = (int (*)(int, char **))dlsym(python, "Py_BytesMain");
    if (!run) {
        fputs("vid2sfm: this Python has no Py_BytesMain\n", stderr);
        return 1;
    }

    static char *fixed[] = {"-s", "-B", "-m", "vid2sfm_portable"};
    const int extra = (int)(sizeof fixed / sizeof fixed[0]);
    char **args = calloc((size_t)argc + extra + 1, sizeof *args);
    if (!args) return 1;
    int n = 0;
    args[n++] = argv[0];
    for (int i = 0; i < extra; i++) args[n++] = fixed[i];
    for (int i = 1; i < argc; i++) args[n++] = argv[i];
    return run(n, args);
}
