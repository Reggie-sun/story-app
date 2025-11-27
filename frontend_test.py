#!/usr/bin/env python3
"""
模拟前端"一键生成故事+图片"功能的完整测试
"""

import asyncio
import httpx
import json

# 前端默认配置（按照用户要求）
FRONTEND_CONFIG = {
    "character_name": "亚托克斯",
    "input_text": "身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。",
    "num_pages": 6,
    "target_words": 35,
    "character_canon": {
        "hair": {"color": "unknown", "length": "unknown", "style": "unknown"},
        "eyes": {"color": "red"},
        "attire": {"dominant_color": "black", "category": "demonic armor"},
        "accessories": ["massive dark wings", "battle helmet with horns", "glowing crimson greatsword"],
        "body_type": "tall muscular build",
        "skin_color": "unknown"
    },
    "enable_canon_mode": True,
    "character_mode": "text",
    "lora_name": "亚托克斯5",
    "lora_scale": 1.0,
    "negative_prompt": "",
    "seed": None,
    "num_inference_steps": 25,
    "guidance_scale": 7.5
}

async def frontend_full_generation():
    """模拟前端一键生成故事+图片"""
    print("🚀 模拟前端一键生成故事+图片")
    print("📋 配置: LoRA=亚托克斯5, Words/Page=35, Canon=ON")
    print("🎭 角色: 身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士")

    async with httpx.AsyncClient(timeout=300) as client:
        # 步骤1: 生成故事
        print("\n📖 步骤1: 生成故事...")
        story_response = await client.post(
            "http://localhost:8004/api/story/generate",
            json=FRONTEND_CONFIG
        )

        if story_response.status_code != 200:
            print(f"❌ 故事生成失败: {story_response.status_code}")
            print(story_response.text)
            return False

        story_data = story_response.json()
        print(f"✅ 故事生成成功! 生成 {len(story_data['pages'])} 页")

        # 显示图片蓝本
        blueprint = story_data['image_blueprint']
        print(f"🎨 图片蓝本: {blueprint[:200]}...")

        # 步骤2: 为每页生成图片
        print("\n🎨 步骤2: 生成图片...")
        success_count = 0

        for i, page in enumerate(story_data['pages'][:2]):  # 只测试前2页
            print(f"\n--- 生成第 {page['page']} 页 ---")
            print(f"📝 文本: {page['text'][:100]}...")

            image_config = {
                "scene_text": page['text'],
                "character_blueprint": blueprint,
                "character_mode": FRONTEND_CONFIG['character_mode'],
                "lora_name": FRONTEND_CONFIG['lora_name'],
                "lora_scale": FRONTEND_CONFIG['lora_scale'],
                "negative_prompt": FRONTEND_CONFIG['negative_prompt'],
                "seed": None,  # 每页不同种子
                "num_inference_steps": FRONTEND_CONFIG['num_inference_steps'],
                "guidance_scale": FRONTEND_CONFIG['guidance_scale'],
                "enable_canon_mode": FRONTEND_CONFIG['enable_canon_mode'],
                "character_canon": FRONTEND_CONFIG['character_canon']
            }

            # 生成图片
            image_response = await client.post(
                "http://localhost:8004/api/image/generate",
                json=image_config,
                timeout=300
            )

            if image_response.status_code == 200:
                image_data = image_response.json()
                print(f"✅ 第{page['page']}页图片生成成功!")
                print(f"📏 大小: {len(image_data['image_base64']) // 1024}KB")
                print(f"🎲 种子: {image_data['seed']}")

                # 保存图片
                import base64
                img_bytes = base64.b64decode(image_data['image_base64'].split(',')[1])
                filename = f"/home/reggie/vscode_folder/story_gen/frontend_page_{page['page']}.png"

                with open(filename, 'wb') as f:
                    f.write(img_bytes)
                print(f"💾 保存到: {filename}")

                success_count += 1

                # 用Chrome打开查看
                import subprocess
                subprocess.run(["google-chrome", filename], check=False)

            else:
                print(f"❌ 第{page['page']}页图片生成失败: {image_response.status_code}")
                print(f"错误: {image_response.text}")

        # 总结结果
        print(f"\n🎉 前端生成完成!")
        print(f"📊 成功率: {success_count}/2 ({success_count/2*100:.0f}%)")

        if success_count >= 1:
            print("✅ 修复效果良好，可以查看生成的图片")
            return True
        else:
            print("❌ 需要进一步优化")
            return False

if __name__ == "__main__":
    asyncio.run(frontend_full_generation())