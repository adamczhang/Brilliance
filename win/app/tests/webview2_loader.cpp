// Test-only x64 loader. The working directory stands in for the system install.
// Each candidate supplies a version independently of the host's executable check.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

extern "C" __declspec(dllexport) HRESULT WINAPI
GetAvailableCoreWebView2BrowserVersionString(PCWSTR folder, PWSTR* version) {
    *version = nullptr;
    std::wifstream file(std::filesystem::path(folder ? folder : L".") / L"version.txt");
    std::wstring value;
    if (!std::getline(file, value)) return HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND);
    const auto bytes = (value.size() + 1) * sizeof(wchar_t);
    *version = static_cast<PWSTR>(CoTaskMemAlloc(bytes));
    if (!*version) return E_OUTOFMEMORY;
    std::memcpy(*version, value.c_str(), bytes);
    return S_OK;
}

extern "C" __declspec(dllexport) HRESULT WINAPI
CreateCoreWebView2EnvironmentWithOptions(PCWSTR, PCWSTR, void*, void*) {
    return E_UNEXPECTED;  // Discovery must finish before the host creates a browser.
}
