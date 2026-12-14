#include "cudaCrop.h"
#include "cudaDraw.h"
#include "cudaFont.h"
#include "cudaOverlay.h"
#include "cudaWarp.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void check_cuda(cudaError_t status, const char* call) {
	if (status != cudaSuccess)
		throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}

using Pixels = std::vector<uchar4>;

class DeviceImage {
public:
	explicit DeviceImage(const Pixels& pixels) : size_(pixels.size()) {
		check_cuda(cudaAllocateReady(&data_, size_ * sizeof(uchar4)), "cudaMalloc");
		check_cuda(cudaMemcpy(data_, pixels.data(), size_ * sizeof(uchar4), cudaMemcpyHostToDevice), "upload");
	}
	~DeviceImage() { (void)cudaReleaseReady(data_); }
	DeviceImage(const DeviceImage&) = delete;
	DeviceImage& operator=(const DeviceImage&) = delete;
	uchar4* data() const { return data_; }

	Pixels read() const {
		Pixels pixels(size_);
		check_cuda(cudaMemcpy(pixels.data(), data_, size_ * sizeof(uchar4), cudaMemcpyDeviceToHost), "read output");
		return pixels;
	}

private:
	size_t size_;
	uchar4* data_ = nullptr;
};

void equal(const Pixels& actual, const Pixels& expected, const char* operation) {
	check(actual.size() == expected.size(), "image size changed");
	for (size_t i = 0; i < expected.size(); ++i)
		if (std::memcmp(&actual[i], &expected[i], sizeof(uchar4)) != 0)
			throw std::runtime_error(std::string(operation) + " pixel mismatch at " + std::to_string(i));
}

Pixels pattern(int width, int height) {
	Pixels pixels(width * height);
	for (int y = 0; y < height; ++y)
		for (int x = 0; x < width; ++x)
			pixels[y * width + x] = make_uchar4(5 * x, 9 * y, x + y, 255);
	return pixels;
}

void crop_and_warp() {
	const int w = 13, h = 9;
	const auto pixels = pattern(w, h);
	DeviceImage input(pixels);
	DeviceImage cropped(Pixels(7 * 5, make_uchar4(1, 1, 1, 1)));
	check_cuda(cudaCrop(input.data(), cropped.data(), make_int4(3, 2, 10, 7), w, h), "cudaCrop");
	Pixels expected;
	for (int y = 2; y < 7; ++y)
		expected.insert(expected.end(), pixels.begin() + y * w + 3, pixels.begin() + y * w + 10);
	equal(cropped.read(), expected, "offset crop");

	const float forward[2][3] = {{1, 0, 2}, {0, 1, -1}};
	const auto black = make_uchar4(0, 0, 0, 0);
	DeviceImage warped(Pixels(w * h, make_uchar4(1, 1, 1, 1)));
	check_cuda(cudaWarpAffine(input.data(), warped.data(), w, h, forward), "cudaWarpAffine");
	expected.assign(w * h, black);
	for (int y = 0; y < h - 1; ++y)
		for (int x = 2; x < w; ++x)
			expected[y * w + x] = pixels[(y + 1) * w + x - 2];
	equal(warped.read(), expected, "translated affine warp");
}

void overlay_and_draw() {
	const int w = 21, h = 13, pitch = 26, source_pitch = 10;
	const uchar4 base = make_uchar4(12, 29, 34, 255), red = make_uchar4(230, 7, 3, 255);
	auto expected = Pixels(pitch * h, base);
	const auto stamp = pattern(source_pitch, 6);
	DeviceImage image(expected), overlay(stamp);
	check_cuda(cudaOverlayPitch(overlay.data(), 7, 6, source_pitch * sizeof(uchar4),
	                           image.data(), w, h, pitch * sizeof(uchar4), IMAGE_RGBA8, 17, 8, 0), "cudaOverlayPitch");
	for (int y = 8; y < h; ++y)
		for (int x = 17; x < w; ++x)
			expected[y * pitch + x] = stamp[(y - 8) * source_pitch + x - 17];
	equal(image.read(), expected, "clipped pitched overlay");
	check_cuda(cudaDrawRect(image.data(), image.data(), w, h, pitch * sizeof(uchar4), IMAGE_RGBA8, 2, 3, 8, 7,
	                        make_float4(230, 7, 3, 255)), "cudaDrawRect");
	for (int y = 3; y < 7; ++y)
		for (int x = 2; x < 8; ++x)
			expected[y * pitch + x] = red;
	equal(image.read(), expected, "pitched rectangle and row padding");
}

void circle_and_line() {
	const int w = 22, h = 15;
	auto expected = pattern(w, h);
	DeviceImage image(expected);
	const auto paint = make_float4(20, 70, 150, 255);
	const auto ink = make_uchar4(20, 70, 150, 255);
	check_cuda(cudaDrawCircle(image.data(), image.data(), w, h, IMAGE_RGBA8, 1, 8, 5, 2, paint), "cudaDrawCircle");
	for (int y = 0; y < h; ++y)
		for (int x = 0; x < w; ++x) {
			const int dx = x - 1, dy = y - 8;
			if (dx * dx + dy * dy > 4 && dx * dx + dy * dy < 25)
				expected[y * w + x] = ink;
		}
	equal(image.read(), expected, "ring clipped at left edge");

	check_cuda(cudaDrawLine(image.data(), image.data(), w, h, IMAGE_RGBA8, 7, 4, 17, 4, paint, 1), "cudaDrawLine");
	for (int x = 7; x <= 17; ++x)
		for (int y = 3; y <= 5; ++y)
			expected[y * w + x] = ink;
	expected[4 * w + 6] = expected[4 * w + 18] = ink;
	equal(image.read(), expected, "horizontal line and endpoints");
}

void font() {
	const int w = 80, h = 40, dx = 6, dy = 3;
	const auto black = make_uchar4(0, 0, 0, 255);
	const Pixels clear(w * h, black);
	DeviceImage first(clear), shifted(clear);
	std::unique_ptr<cudaFont> font(cudaFont::Create(18.0f));
	check(bool(font), "cannot open the default TrueType font");
	const auto white = make_float4(255, 255, 255, 255);
	check(font->OverlayText(first.data(), w, h, "4K", 3, 3, white), "cannot draw first text");
	const auto drawn = first.read();
	check(font->OverlayText(shifted.data(), w, h, "4K", 3 + dx, 3 + dy, white), "cannot draw translated text");
	Pixels expected = clear;
	size_t ink = 0;
	for (int y = 0; y < h; ++y)
		for (int x = 0; x < w; ++x) {
			const auto p = drawn[y * w + x];
			if (!p.x && !p.y && !p.z)
				continue;
			check(p.x == p.y && p.y == p.z && x >= 3 && y >= 3 && x + dx < w && y + dy < h,
			      "unexpected glyph color or position");
			expected[(y + dy) * w + x + dx] = p;
			++ink;
		}
	check(ink > 0, "text did not mark a pixel");
	equal(shifted.read(), expected, "translated glyph mask");
}
} // namespace

int main() {
	try {
		crop_and_warp();
		overlay_and_draw();
		circle_and_line();
		font();
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "%s\n", e.what());
		return 1;
	}
}
