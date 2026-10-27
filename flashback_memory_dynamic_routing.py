"""Historical FlashBackMemory with iterative dynamic routing.

Extracted from the commented FlashBackMemory block in the saved
predrnnv2_modules.py (saved 2026-03-25, Asia/Shanghai).
Source Library ID: libfile_3394b8b7eedc8191bec37aeba9d9e5a9
Only the outer comment prefix was removed and required imports were added.
The algorithm and parameter defaults are preserved, including the 3x3 gate.
This extraction does not establish which version produced the paper results.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class FlashBackMemory(nn.Module):
    def __init__(self, num_hidden, height, width, max_memory_size=30, use_dynamic_routing=True, routing_iters=3):
        super(FlashBackMemory, self).__init__()
        self.num_hidden = num_hidden
        self.height = height
        self.width = width
        self.max_memory_size = max_memory_size
        self.memory = []
        self.batch_size = None
        self.use_dynamic_routing = use_dynamic_routing
        self.routing_iters = routing_iters  # 动态路由迭代次数

        self.fusion_gate = nn.Sequential(
            nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def add_memory(self, h):
        self.batch_size = h.size(0)

        adjusted_memory = []
        for m in self.memory:
            if m.size(0) < self.batch_size:
                padding = torch.zeros(
                    self.batch_size - m.size(0),
                    self.num_hidden,
                    self.height,
                    self.width,
                    device=m.device,
                    dtype=m.dtype
                )
                m = torch.cat([m, padding], dim=0)
            elif m.size(0) > self.batch_size:
                m = m[:self.batch_size]
            adjusted_memory.append(m)

        self.memory = adjusted_memory

        if len(self.memory) >= self.max_memory_size:
            self.memory.pop(0)
        self.memory.append(h.detach())

    def dynamic_routing_similarity(self, h):
        if not self.memory:
            return h

        for i, m in enumerate(self.memory):
            if m.size(0) != h.size(0):
                if m.size(0) > h.size(0):
                    self.memory[i] = m[:h.size(0)]
                else:
                    padding = torch.zeros(
                        h.size(0) - m.size(0),
                        m.size(1),
                        m.size(2),
                        m.size(3),
                        device=m.device,
                        dtype=m.dtype
                    )
                    self.memory[i] = torch.cat([m, padding], dim=0)

        # Flatten memory and h for similarity computation
        h_flat = h.view(h.size(0), -1)  # [B, C*H*W]
        # print("展平后的h大小为：" , h_flat.shape)

        memory_stack = torch.stack(self.memory, dim=1)  # [B, K, C, H, W]
        # print("Memory的大小为：" , memory_stack.shape)
        memories_flat = memory_stack.view(memory_stack.size(0), memory_stack.size(1), -1)  # [B, K, C*H*W]
        # print("Memory展平后的大小为：" , memories_flat.shape)


        # Initial similarity
        similarities = torch.cosine_similarity(h_flat.unsqueeze(1), memories_flat, dim=2)  # [B, K]
        # print("相似度得分大小" , similarities.shape)
        b = similarities.clone()

        for _ in range(self.routing_iters):
            c = F.softmax(b, dim=1)  # [B, K]
            c_expand = c.unsqueeze(2).unsqueeze(3).unsqueeze(4)  # [B, K, 1, 1, 1]
            weighted_memory = (c_expand * memory_stack).sum(dim=1)  # [B, C, H, W]

            weighted_memory_flat = weighted_memory.flatten(1).unsqueeze(1)  # [B, 1, C*H*W]
            b = b + (weighted_memory_flat * memories_flat).sum(dim=2)  # [B, K]

        # Final aggregation
        c = F.softmax(b, dim=1)
        c_expand = c.unsqueeze(2).unsqueeze(3).unsqueeze(4)  # [B, K, 1, 1, 1]
        weighted_memory = (c_expand * memory_stack).sum(dim=1)  # [B, C, H, W]

        # Fusion
        fusion_input = torch.cat([h, weighted_memory], dim=1)  # [B, 2C, H, W]
        gate = self.fusion_gate(fusion_input)
        refined_state = gate * weighted_memory + (1 - gate) * h

        return refined_state

    def compute_similarity(self, h):
        if self.use_dynamic_routing:
            return self.dynamic_routing_similarity(h)

        if not self.memory:
            return h

        for i, m in enumerate(self.memory):
            if m.size(0) != h.size(0):
                if m.size(0) > h.size(0):
                    self.memory[i] = m[:h.size(0)]
                else:
                    padding = torch.zeros(
                        h.size(0) - m.size(0),
                        m.size(1),
                        m.size(2),
                        m.size(3),
                        device=m.device,
                        dtype=m.dtype
                    )
                    self.memory[i] = torch.cat([m, padding], dim=0)

        similarities = [torch.cosine_similarity(h.flatten(1), m.flatten(1), dim=1).unsqueeze(-1)
                        for m in self.memory]
        similarities = torch.cat(similarities, dim=-1)
        weights = F.softmax(similarities, dim=-1)

        memory_stack = torch.stack(self.memory, dim=1)
        weights = weights.unsqueeze(2).unsqueeze(3).unsqueeze(4)

        weighted_memory = torch.sum(weights * memory_stack, dim=1)

        fusion_input = torch.cat([h, weighted_memory], dim=1)
        gate = self.fusion_gate(fusion_input)
        refined_state = gate * weighted_memory + (1 - gate) * h

        return refined_state
