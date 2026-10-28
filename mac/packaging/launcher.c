/* launcher.c - the executables in HolomedStackCounter.app/Contents/MacOS.
 *
 * Each one embeds the bundled Python (Contents/Resources/python, python-build-standalone 3.9) in its own process and runs
 * one script from Contents/Resources/app with this process's arguments. Running in-process, rather than exec'ing python,
 * keeps the .app as the main bundle, so macOS shows the app's name and Dock icon. build_app.sh compiles it twice:
 *   HolomedStackCounter   -DSCRIPT='"mac/gui/launch.py"'      mode chooser (local Qt app also supports --selftest)
 *   fetch-models          -DSCRIPT='"tools/fetch_models.py"'  the weights fetcher (defaults to the app's data root)
 *
 * Python runs isolated, like `python -I`: PYTHON* variables and ~/.local site-packages are ignored. Byte code is cached in
 * ~/Library/Caches/HolomedStackCounter/pycache, so the signed bundle is never written to. sys.executable is the bundled
 * python3.9, so subprocesses that run sys.executable get a plain interpreter; PYTHONNOUSERSITE=1 is exported for them.
 * PATH gains /opt/homebrew/bin and /usr/local/bin: apps opened from Finder get a minimal PATH, and ffmpeg (the PTZ cameras)
 * and aws (fetching from S3) usually live there.
 */
#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SCRIPT
#error "build with -DSCRIPT='\"path/inside/Contents/Resources/app\"'"
#endif

static void up(char *p) {
    char *s = strrchr(p, '/');
    if (s) *s = 0;
}

static int done(PyConfig *c, PyStatus st) {
    PyConfig_Clear(c);
    if (PyStatus_IsExit(st)) return st.exitcode;
    Py_ExitStatusException(st);  /* prints the error and exits */
    return 1;
}

#define TRY(x) do { st = (x); if (PyStatus_Exception(st)) return done(&c, st); } while (0)

int main(int argc, char **argv) {
    char buf[PATH_MAX], contents[PATH_MAX], home[PATH_MAX], exe[PATH_MAX], script[PATH_MAX], cache[PATH_MAX];
    uint32_t n = sizeof buf;
    if (_NSGetExecutablePath(buf, &n) != 0 || !realpath(buf, contents)) {
        fprintf(stderr, "launcher: cannot resolve its own path\n");
        return 1;
    }
    up(contents);  /* .../X.app/Contents/MacOS/<name> -> .../X.app/Contents */
    up(contents);
    snprintf(home, sizeof home, "%s/Resources/python", contents);
    snprintf(exe, sizeof exe, "%s/bin/python3.9", home);
    snprintf(script, sizeof script, "%s/Resources/app/%s", contents, SCRIPT);
    const char *h = getenv("HOME");
    snprintf(cache, sizeof cache, "%s/Library/Caches/HolomedStackCounter/pycache", h && *h ? h : "/tmp");

    const char *path = getenv("PATH");
    size_t len = (path ? strlen(path) : 0) + 64;
    char *newpath = malloc(len);
    snprintf(newpath, len, "%s:/opt/homebrew/bin:/usr/local/bin", path && *path ? path : "/usr/bin:/bin:/usr/sbin:/sbin");
    setenv("PATH", newpath, 1);
    free(newpath);
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    setenv("PYTHONNOUSERSITE", "1", 1);

    char **av = malloc(sizeof(char *) * (argc + 1));
    av[0] = script;  /* sys.argv = [script, args...] */
    for (int i = 1; i < argc; i++) av[i] = argv[i];
    av[argc] = NULL;

    PyStatus st;
    PyConfig c;
    PyConfig_InitPythonConfig(&c);
    c.isolated = 1;
    c.use_environment = 0;
    c.user_site_directory = 0;
    c.parse_argv = 0;
    TRY(PyConfig_SetBytesString(&c, &c.home, home));
    TRY(PyConfig_SetBytesString(&c, &c.program_name, exe));
    TRY(PyConfig_SetBytesString(&c, &c.executable, exe));
    TRY(PyConfig_SetBytesString(&c, &c.pycache_prefix, cache));
    TRY(PyConfig_SetBytesString(&c, &c.run_filename, script));
    TRY(PyConfig_SetBytesArgv(&c, argc, av));
    TRY(Py_InitializeFromConfig(&c));
    PyConfig_Clear(&c);
    return Py_RunMain();
}
