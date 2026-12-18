#include "NeuralAudioCAPI/NeuralAudioCApi.h"
#include <stdio.h>
#include <string.h>

int main(void)
{
    const char* version = GetNeuralAudioVersion();
    if (!version || strcmp(version, EXPECTED_NEURALAUDIO_VERSION) != 0)
    {
        fprintf(stderr, "C API version mismatch: expected %s, got %s\n",
                EXPECTED_NEURALAUDIO_VERSION, version ? version : "(null)");
        return 1;
    }
    printf("NeuralAudio C API version: %s\n", version);
    return 0;
}
