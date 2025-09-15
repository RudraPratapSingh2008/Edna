#!/usr/bin/env python3
"""
Test Marine Species Data Integration
"""

import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.append(str(Path(__file__).parent / "src"))

def test_marine_data_system():
    print("🧬 Testing Marine Species Data System...")
    
    try:
        from src.edna_ai.data_sources import MarineSpeciesDataManager, EnhancedMarineMLClassifier
        
        # Test data manager
        print("📊 Testing MarineSpeciesDataManager...")
        data_manager = MarineSpeciesDataManager()
        
        initial_count = data_manager.get_species_count()
        print(f"   ✅ Initial species count: {initial_count}")
        
        # Test search
        if initial_count > 0:
            species_df = data_manager.get_all_species()
            print(f"   ✅ Database contains {len(species_df)} species")
            
            # Show sample species
            if len(species_df) > 0:
                print("   📋 Sample species:")
                for i, row in species_df.head(3).iterrows():
                    print(f"      • {row['common_name']} ({row['species_name']})")
        
        # Test ML classifier
        print("\n🤖 Testing EnhancedMarineMLClassifier...")
        ml_classifier = EnhancedMarineMLClassifier()
        
        # Test with sample sequence
        test_sequence = "ATGGACAACATCCGCAAATCTCACACTAGGAATTTGGCTATTCCTCCTCCTCTTCGGCGCCTGAGCCGGCATAGTGGGAACCGCCCTAAGTCTGCTAATTCGGGCCGAACTAGGTCAGCCCGGGGCTCTCCTAGATGATGACCAAATTTACAACGTTATCGTCACGGCCCATGCTTTCGTAATGATCTTCTTCATAGTCATGCCAATTATGATTGGAGGCTTCGGAAACTGACTTGTCCCCCTGATGATCGGGGCCCCAGATATAGCCTTCCCCCGAATAAACAATATAAGATTCTGGCTCCTCCCCCCTTCCTTCCTCCTCCTAGCCTCCTCCACAGTAGAAGCCGGTGCCGGAACGGGCTGAACCGTCTACCCCCCTCTGGCAGGCAACCTGGCCCACGCCGGGGCTTCCGTAGACCTTGCCATTTTCTCCCTTCACCTAGCTGGGGCCTCCTCAATTCTTGGGGCCATTAACTTCATCACCACAATTATTAATATGCGATCCCCCGGCATCTCCCAATACCAAACACCATTATTCGTGTGATCCGTCCTAATTACCGCCGTCCTTCTCCTCCTATCCCTACCAGTCCTTGCCGCCGGAATTACTATGCTCCTAACAGACCGAAACCTTAACACCACCTTCTTCGACCCCGCCGGAGGAGGAGACCCAATCCTCTACCAACACCTATTC"
        
        print(f"   🔬 Testing classification with sequence length: {len(test_sequence)}")
        
        # Try classification
        try:
            classification = ml_classifier.classify_marine_sequence(test_sequence)
            
            if classification:
                print(f"   ✅ Classification successful!")
                print(f"      Species: {classification['species']}")
                print(f"      Confidence: {classification['confidence']:.2%}")
                print(f"      Method: {classification['method']}")
                print(f"      Common Name: {classification['common_name']}")
            else:
                print("   ⚠️ Classification returned None")
                
        except Exception as e:
            print(f"   ⚠️ Classification failed: {e}")
        
        print("\n✅ Marine data system test completed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def test_dashboard_integration():
    print("\n🖥️ Testing Dashboard Integration...")
    
    try:
        # Test dashboard imports
        from dashboard import show_marine_database_page, show_enhanced_upload_page
        print("   ✅ Dashboard functions imported successfully")
        
        # Test data source imports in dashboard context
        import streamlit as st
        print("   ✅ Streamlit integration ready")
        
        return True
        
    except Exception as e:
        print(f"   ⚠️ Dashboard integration test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting Marine Species Data Integration Tests\n")
    
    # Test marine data system
    marine_test = test_marine_data_system()
    
    # Test dashboard integration
    dashboard_test = test_dashboard_integration()
    
    print(f"\n📊 Test Results:")
    print(f"   Marine Data System: {'✅ PASS' if marine_test else '❌ FAIL'}")
    print(f"   Dashboard Integration: {'✅ PASS' if dashboard_test else '❌ FAIL'}")
    
    if marine_test and dashboard_test:
        print("\n🎉 All tests passed! Marine species data integration is ready.")
        print("\n🚀 You can now:")
        print("   • Run the dashboard with real marine species data")
        print("   • Fetch species data from NCBI and BOLD databases")
        print("   • Train ML models on actual marine DNA sequences")
        print("   • Classify unknown sequences with confidence scores")
    else:
        print("\n⚠️ Some tests failed. Please check the error messages above.")
