/* pin.c -- the test pins' storage and setter (ktqi_pin.h). */
#include "ktqi_pin.h"

int64_t ktqi_pins[KTQI_PIN_N];

void ktqi_test_pin(int pin, int64_t value) {
    if (pin >= 0 && pin < KTQI_PIN_N) ktqi_pins[pin] = value;
}
