// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// NVTX 3 is header-only. Emit one externally callable definition per API
// instead of the default static inline functions in every translation unit.
#define NVTX_DECLSPEC
#include <nvtx3/nvToolsExt.h>
