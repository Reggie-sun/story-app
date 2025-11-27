#!/usr/bin/env python3
"""
最终测试 - 验证修复后的效果
使用亚托克斯5配置，Words/Page: 35
"""

import asyncio
import httpx
import json

# 最终测试配置 - 模拟前端实际使用
FINAL_TEST_CONFIG = {
    "character_name": "亚托克斯",
    "input_text": "身披黑色恶魔铠甲、红色瞳孔，背后黑暗巨翼，手持炽红巨剑的暗裔战士；身形高大，肌肉紧绷，面容被战盔遮挡，气质冷酷寡言。亚托克斯在符文大陆的废墟战场上挥舞着他的暗裔屠刀，寻找着真正值得尊敬的对手。",
    "num_pages": 6,
    "target_words": 35,
    "character_canon": {
        "appearance": {
            "armor": "黑色恶魔铠甲，装饰华丽",
            "eyes": "红色瞳孔，发光",
            "wings": "黑暗巨翼，庞大",
            "weapon": "炽红巨剑，暗裔屠刀，巨大",
            "body": "身形高大，肌肉紧绷",
            "helmet": "战盔，遮挡面容"
        },
        "personality": "冷酷寡言，寻求强大对手",
        "species": "暗裔战士"
    },
    "enable_canon_mode": True,
    "character_mode": "text",
    "lora_name": "亚托克斯5",
    "lora_scale": 1.0,
    "negative_prompt": "",
    "seed": None,
    "num_inference_steps": 25,  # 增加步数提高质量
    "guidance_scale": 8.0
}

async def final_test():
    """完整的前端到后端测试流程"""

    # 第一步：生成故事
    print("🚀 开始最终测试 - 亚托克斯5角色生成")
    print("📋 配置: LoRA=亚托克斯5, Words/Page=35, Steps=25, Guidance=8.0")

    async with httpx.AsyncClient(timeout=300) as client:
        # 生成故事
        story_response = await client.post(
            "http://localhost:8000/api/story/generate",
            json=FINAL_TEST_CONFIG
        )

        if story_response.status_code != 200:
            print(f"❌ 故事生成失败: {story_response.status_code}")
            print(story_response.text)
            return False

        story_data = story_response.json()
        print(f"✅ 故事生成成功! 页数: {len(story_data['pages'])}")
        print(f"🎨 图片蓝本质量检查: {len(story_data['image_blueprint'])} 字符")

        # 打印故事前两页
        print("\n📖 生成的故事预览:")
        for i, page in enumerate(story_data['pages'][:2]):
            print(f"Page {page['page']}: {page['text']}")

        # 为每页生成图片
        print("\n🎨 开始生成图片...")
        success_count = 0

        for i, page in enumerate(story_data['pages']):
            print(f"\n--- 生成第{page['page']}页图片 ---")

            image_config = {
                "scene_text": page['text'],
                "character_blueprint": story_data['image_blueprint'],
                "character_mode": FINAL_TEST_CONFIG['character_mode'],
                "lora_name": FINAL_TEST_CONFIG['lora_name'],
                "lora_scale": FINAL_TEST_CONFIG['lora_scale'],
                "negative_prompt": FINAL_TEST_CONFIG['negative_prompt'],
                "seed": None,  # 让每页生成不同图片
                "num_inference_steps": FINAL_TEST_CONFIG['num_inference_steps'],
                "guidance_scale": FINAL_TEST_CONFIG['guidance_scale'],
                "enable_canon_mode": FINAL_TEST_CONFIG['enable_canon_mode'],
                "character_canon": FINAL_TEST_CONFIG['character_canon']
            }

            image_response = await client.post(
                "http://localhost:8000/api/image/generate",
                json=image_config,
                timeout=300
            )

            if image_response.status_code == 200:
                image_data = image_response.json()
                print(f"✅ 第{page['page']}页图片生成成功!")
                print(f"📏 图片大小: {len(image_data['image_base64'])} 字节")
                print(f"🎲 使用种子: {image_data['seed']}")

                # 保存图片
                import base64
                img_data = image_data['image_base64'].split(',')[1]
                filename = f"/home/reggie/vscode_folder/story_gen/atrox_page_{page['page']}.png"

                with open(filename, 'wb') as f:
                    f.write(base64.b64decode(img_data))
                print(f"💾 图片已保存: {filename}")

                success_count += 1
            else:
                print(f"❌ 第{page['page']}页图片生成失败: {image_response.status_code}")
                print(f"错误信息: {image_response.text}")

        print(f"\n🎉 最终测试完成!")
        print(f"📊 成功率: {success_count}/{len(story_data['pages'])} ({success_count/len(story_data['pages'])*100:.1f}%)")

        if success_count >= len(story_data['pages']) * 0.8:  # 80%成功率
            print("✅ 测试通过! 修复效果良好")
            return True
        else:
            print("❌ 测试未完全通过，需要进一步优化")
            return False

if __name__ == "__main__":
    asyncio.run(final_test())