#!/usr/bin/env python3
"""
快速测试脚本 - 根据实际生成结果调整prompt
"""

import asyncio
import httpx
import json

# 使用实际前端配置的测试数据
QUICK_TEST = {
    "character_name": "亚托克斯",
    "input_text": "身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。亚托克斯站在毁灭的战场上，寻找着能够挑战他的强大对手。",
    "num_pages": 3,
    "target_words": 35,
    "character_canon": {
        "hair": {"color": "unknown", "length": "unknown", "style": "unknown"},
        "eyes": {"color": "red"},
        "attire": {"dominant_color": "black", "category": "demonic armor"},
        "accessories": ["massive dark wings", "ornate battle helmet", "glowing crimson greatsword"],
        "body_type": "tall muscular build",
        "skin_color": "unknown"
    },
    "enable_canon_mode": True,
    "character_mode": "text",
    "lora_name": "亚托克斯5",
    "lora_scale": 1.0,
    "negative_prompt": "",
    "seed": 12345,  # 固定种子便于比较
    "num_inference_steps": 30,
    "guidance_scale": 7.5
}

async def quick_test():
    print("🚀 快速测试 - 亚托克斯5")
    print("📋 配置: LoRA=亚托克斯5, Words/Page=35, Seed=12345")

    async with httpx.AsyncClient(timeout=300) as client:
        # 生成故事
        story_resp = await client.post(
            "http://localhost:8004/api/story/generate",
            json=QUICK_TEST
        )

        if story_resp.status_code != 200:
            print(f"❌ 故事生成失败: {story_resp.status_code}")
            return

        story = story_resp.json()
        print(f"✅ 故事生成成功!")
        print(f"🎨 图片蓝本: {story['image_blueprint'][:200]}...")

        # 只生成第一页图片进行快速测试
        page1 = story['pages'][0]
        img_config = {
            "scene_text": page1['text'],
            "character_blueprint": story['image_blueprint'],
            "character_mode": QUICK_TEST['character_mode'],
            "lora_name": QUICK_TEST['lora_name'],
            "lora_scale": QUICK_TEST['lora_scale'],
            "negative_prompt": QUICK_TEST['negative_prompt'],
            "seed": QUICK_TEST['seed'],
            "num_inference_steps": QUICK_TEST['num_inference_steps'],
            "guidance_scale": QUICK_TEST['guidance_scale'],
            "enable_canon_mode": QUICK_TEST['enable_canon_mode'],
            "character_canon": QUICK_TEST['character_canon']
        }

        img_resp = await client.post(
            "http://localhost:8004/api/image/generate",
            json=img_config
        )

        if img_resp.status_code != 200:
            print(f"❌ 图片生成失败: {img_resp.status_code}")
            print(img_resp.text)
            return

        img_data = img_resp.json()
        print(f"✅ 图片生成成功!")
        print(f"📏 大小: {len(img_data['image_base64'])} 字节")
        print(f"🎲 种子: {img_data['seed']}")

        # 保存图片
        import base64
        img_bytes = base64.b64decode(img_data['image_base64'].split(',')[1])
        with open('/home/reggie/vscode_folder/story_gen/quick_test_result.png', 'wb') as f:
            f.write(img_bytes)
        print("💾 图片已保存: /home/reggie/vscode_folder/story_gen/quick_test_result.png")

        # 打印第一页文本
        print(f"\n📖 第一页内容: {page1['text']}")

if __name__ == "__main__":
    asyncio.run(quick_test())