#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>

#include <cstdint>
#include <optional>
#include <vector>

std::vector<at::Tensor> scan_forward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& state,
    const at::Tensor& slots_k, const at::Tensor& slots_v, const at::Tensor& recency,
    int64_t step, double alpha, double tau, double scale, bool save_history);

std::vector<at::Tensor> scan_backward_cuda(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& beta, const at::Tensor& gamma, const at::Tensor& checkpoints,
    const at::Tensor& tape, const at::Tensor& victims, const at::Tensor& grad_fast,
    const at::Tensor& grad_recalled, const std::optional<at::Tensor>& grad_state,
    const std::optional<at::Tensor>& grad_slots_k, const std::optional<at::Tensor>& grad_slots_v,
    double alpha, double tau, double scale);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scan_forward", &scan_forward_cuda);
  m.def("scan_backward", &scan_backward_cuda);
}
