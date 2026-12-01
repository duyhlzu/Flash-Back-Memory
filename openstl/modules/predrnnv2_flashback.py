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
        self.routing_iters = routing_iters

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

        memory_stack = torch.stack(self.memory, dim=1)  # [B, K, C, H, W]
        memories_flat = memory_stack.view(memory_stack.size(0), memory_stack.size(1), -1)  # [B, K, C*H*W]


        # Initial similarity
        similarities = torch.cosine_similarity(h_flat.unsqueeze(1), memories_flat, dim=2)  # [B, K]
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

class SpatioTemporalLSTMCellv2(nn.Module):

    def __init__(self, in_channel, num_hidden, height, width, filter_size, stride, layer_norm):
        super(SpatioTemporalLSTMCellv2, self).__init__()

        self.num_hidden = num_hidden
        self.padding = filter_size // 2
        self._forget_bias = 1.0
        if layer_norm:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 7, height, width])
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 4, height, width])
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden * 3, height, width])
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
                nn.LayerNorm([num_hidden, height, width])
            )
        else:
            self.conv_x = nn.Sequential(
                nn.Conv2d(in_channel, num_hidden * 7, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_h = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 4, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_m = nn.Sequential(
                nn.Conv2d(num_hidden, num_hidden * 3, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
            self.conv_o = nn.Sequential(
                nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=filter_size,
                          stride=stride, padding=self.padding, bias=False),
            )
        self.conv_last = nn.Conv2d(num_hidden * 2, num_hidden, kernel_size=1,
                                   stride=1, padding=0, bias=False)

        # Add FlashBack Memory
        self.flashback_memory = FlashBackMemory(num_hidden, height, width)


    def forward(self, x_t, h_t, c_t, m_t):
        x_concat = self.conv_x(x_t)
        h_concat = self.conv_h(h_t)
        m_concat = self.conv_m(m_t)
        i_x, f_x, g_x, i_x_prime, f_x_prime, g_x_prime, o_x = \
            torch.split(x_concat, self.num_hidden, dim=1)
        i_h, f_h, g_h, o_h = torch.split(h_concat, self.num_hidden, dim=1)
        i_m, f_m, g_m = torch.split(m_concat, self.num_hidden, dim=1)

        i_t = torch.sigmoid(i_x + i_h)
        f_t = torch.sigmoid(f_x + f_h + self._forget_bias)
        g_t = torch.tanh(g_x + g_h)

        delta_c = i_t * g_t
        c_new = f_t * c_t + delta_c

        i_t_prime = torch.sigmoid(i_x_prime + i_m)
        f_t_prime = torch.sigmoid(f_x_prime + f_m + self._forget_bias)
        g_t_prime = torch.tanh(g_x_prime + g_m)

        delta_m = i_t_prime * g_t_prime
        m_new = f_t_prime * m_t + delta_m

        mem = torch.cat((c_new, m_new), 1)
        o_t = torch.sigmoid(o_x + o_h + self.conv_o(mem))
        h_new = o_t * torch.tanh(self.conv_last(mem))

        # FlashBack: Compare h_new with memory
        h_new = self.flashback_memory.compute_similarity(h_new)

        # Update memory
        self.flashback_memory.add_memory(h_new)

        return h_new, c_new, m_new, delta_c, delta_m

