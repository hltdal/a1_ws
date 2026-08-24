import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import pygame
import sys

class OmniUINode(Node):
    def __init__(self):
        super().__init__('omni_ui_node')
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # Pygame Arayüz Ayarları
        pygame.init()
        self.width = 400
        self.height = 400
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("A1 Omni Kontrolcüsü")
        
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        
        # Maksimum hız limitleri (RL modelinize uygun şekilde değiştirebilirsiniz)
        self.max_lin_vel = 0.6  # İleri/Geri ve Yana kayma (m/s)
        self.max_ang_vel = 1.0  # Dönüş hızı (rad/s)
        
        # 50 Hz döngü
        self.timer = self.create_timer(0.02, self.ui_loop)
        self.get_logger().info("UI Node başlatıldı. Sol tık ile Yürüme, Sağ tık ile Dönüş (Yaw) kontrolü yapabilirsiniz.")

    def ui_loop(self):
        # Pencereyi kapatma olayını yakala
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        mouse_x, mouse_y = pygame.mouse.get_pos()
        buttons = pygame.mouse.get_pressed()
        
        msg = Twist()
        self.screen.fill((40, 40, 40))
        
        # Merkez çizgilerini çiz (Crosshair)
        pygame.draw.line(self.screen, (100, 100, 100), (self.center_x, 0), (self.center_x, self.height))
        pygame.draw.line(self.screen, (100, 100, 100), (0, self.center_y), (self.width, self.center_y))
        
        # Farenin merkeze göre normalize konumu (-1.0 ile 1.0 arası)
        norm_x = (mouse_x - self.center_x) / self.center_x
        norm_y = (mouse_y - self.center_y) / self.center_y

        if buttons[0]:  # SOL TIK BASILIYSA (İleri-Geri ve Yana Kayma)
            # Y ekseni Pygame'de aşağı doğru artar, ileri gitmek için ters çeviriyoruz
            msg.linear.x = -norm_y * self.max_lin_vel
            # Sağa kaymak için fareyi sağa çekiyoruz (y ekseni negatif yöne gider)
            msg.linear.y = -norm_x * self.max_lin_vel
            
            pygame.draw.circle(self.screen, (0, 255, 0), (mouse_x, mouse_y), 15)
            
        elif buttons[2]:  # SAĞ TIK BASILIYSA (Olduğu yerde dönme - Yaw)
            msg.angular.z = -norm_x * self.max_ang_vel
            pygame.draw.circle(self.screen, (255, 100, 0), (mouse_x, self.center_y), 15)
            
        else: # HİÇBİR ŞEYE BASILMIYORSA (Dur)
            pygame.draw.circle(self.screen, (200, 200, 200), (self.center_x, self.center_y), 10)

        # Anlık değerleri ekrana yazdır
        font = pygame.font.SysFont(None, 24)
        info_text = font.render(f"Vx: {msg.linear.x:.2f} | Vy: {msg.linear.y:.2f} | Yaw: {msg.angular.z:.2f}", True, (255, 255, 255))
        self.screen.blit(info_text, (10, 10))
        
        pygame.display.flip()
        
        # Hız komutunu yayınla
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = OmniUINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        pygame.quit()

if __name__ == '__main__':
    main()