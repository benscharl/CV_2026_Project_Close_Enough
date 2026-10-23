#include <variant>

#include "layerTypes.hpp"
class IRPrinter {
   public:
    IRPrinter(IR ir) : ir_(ir) {}
    IR ir_;
    void printOverview();
    void printNodeInfo(int nodeIdx, Node& node);

   private:
    void printTensorInfo(TensorInfo& info);

    void printNodeAttrs(const Node& node);
    void printAttrs(std::monostate){};
    void printAttrs(const ConvAttr& a);
    void printAttrs(const PoolAttr& a);
    void printAttrs(const GemmAttr& a);

    void printWindowAttrs(const WindowAttr& window);
    std::string getTensorName();
};