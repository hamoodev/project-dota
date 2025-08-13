package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"reflect"
	"strconv"
	"time"

	"github.com/dotabuff/manta"
)

// 30 key properties for temporal mistake detection
var mistakeDetectionProperties = map[string]bool{
	// Core Stats (8)
	"m_iHealth":                                    true,
	"m_iMaxHealth":                                 true,
	"m_flMana":                                     true,
	"m_flMaxMana":                                  true,
	"m_iLevel":                                     true,
	"m_iCurrentLevel":                              true,
	"m_vecDataTeam.0000.m_iTotalEarnedGold":        true,
	"m_vecDataTeam.0000.m_iTotalEarnedXP":          true,
	
	// Positioning & Movement (6)
	"CBodyComponent.m_cellX":                       true,
	"CBodyComponent.m_cellY":                       true,
	"CBodyComponent.m_cellZ":                       true,
	"CBodyComponent.m_angRotation":                 true,
	"m_flMoveSpeed":                                true,
	"m_vecVelocity":                                true,
	
	// Economic Metrics (6)
	"m_vecDataTeam.0000.m_iGoldSpentOnItems":       true,
	"m_vecDataTeam.0000.m_iGoldSpentOnConsumables": true,
	"m_vecDataTeam.0000.m_iGoldSpentOnSupport":     true,
	"m_vecDataTeam.0000.m_iGoldSpentOnBuybacks":    true,
	"m_vecDataTeam.0000.m_iGoldLostToDeath":        true,
	"m_iUnreliableGold":                            true,
	
	// Combat & Performance (10)
	"m_vecPlayerTeamData.0000.m_iKills":            true,
	"m_vecPlayerTeamData.0000.m_iDeaths":           true,
	"m_vecPlayerTeamData.0000.m_iAssists":          true,
	"m_iLastHits":                                  true,
	"m_iDenies":                                    true,
	"m_iHeroDamage":                                true,
	"m_iTowerDamage":                               true,
	"m_iHealingDone":                               true,
	"m_bAlive":                                     true,
	"m_lifeState":                                  true,
}

// Convert any value to string for CSV with better formatting
func toString(v interface{}) string {
	if v == nil {
		return "0"
	}
	
	val := reflect.ValueOf(v)
	switch val.Kind() {
	case reflect.Float32, reflect.Float64:
		return strconv.FormatFloat(val.Convert(reflect.TypeOf(float64(0))).Float(), 'f', 2, 64)
	case reflect.Int, reflect.Int32, reflect.Int64:
		return strconv.FormatInt(val.Int(), 10)
	case reflect.Uint, reflect.Uint32, reflect.Uint64:
		return strconv.FormatUint(val.Uint(), 10)
	case reflect.Bool:
		if val.Bool() {
			return "1"
		}
		return "0"
	case reflect.String:
		return val.String()
	case reflect.Slice:
		// Handle vector types (rotation, velocity)
		if val.Len() > 0 {
			return fmt.Sprintf("%.2f", val.Index(0).Convert(reflect.TypeOf(float64(0))).Float())
		}
		return "0"
	default:
		return fmt.Sprintf("%v", v)
	}
}

// Calculate derived features for mistake detection
func calculateDerivedFeatures(data map[string]interface{}, tick int32) map[string]string {
	derived := make(map[string]string)
	
	// Health percentage
	health := getFloat(data["m_iHealth"])
	maxHealth := getFloat(data["m_iMaxHealth"])
	if maxHealth > 0 {
		derived["health_percentage"] = fmt.Sprintf("%.2f", health/maxHealth*100)
	} else {
		derived["health_percentage"] = "100.00"
	}
	
	// Mana percentage
	mana := getFloat(data["m_flMana"])
	maxMana := getFloat(data["m_flMaxMana"])
	if maxMana > 0 {
		derived["mana_percentage"] = fmt.Sprintf("%.2f", mana/maxMana*100)
	} else {
		derived["mana_percentage"] = "100.00"
	}
	
	// Game time in minutes
	derived["game_time_minutes"] = fmt.Sprintf("%.2f", float64(tick)/30.0/60.0)
	
	// Risk indicators
	if health/maxHealth < 0.3 {
		derived["low_health_risk"] = "1"
	} else {
		derived["low_health_risk"] = "0"
	}
	
	if mana/maxMana < 0.2 {
		derived["low_mana_risk"] = "1"
	} else {
		derived["low_mana_risk"] = "0"
	}
	
	return derived
}

func getFloat(v interface{}) float64 {
	if v == nil {
		return 0
	}
	val := reflect.ValueOf(v)
	switch val.Kind() {
	case reflect.Float32, reflect.Float64:
		return val.Convert(reflect.TypeOf(float64(0))).Float()
	case reflect.Int, reflect.Int32, reflect.Int64:
		return float64(val.Int())
	case reflect.Uint, reflect.Uint32, reflect.Uint64:
		return float64(val.Uint())
	default:
		return 0
	}
}

func main() {
	if len(os.Args) < 2 {
		log.Fatal("Usage: go run mistake_detector.go <replay_file.dem>")
	}
	
	replayFile := os.Args[1]
	timestamp := time.Now().Format("2006-01-02_15-04-05")
	outputFile := fmt.Sprintf("mistake_detection_features_%s.csv", timestamp)

	log.Println("Opening replay:", replayFile)
	f, err := os.Open(replayFile)
	if err != nil {
		log.Fatalf("unable to open replay: %s", err)
	}
	defer f.Close()

	out, err := os.Create(outputFile)
	if err != nil {
		log.Fatalf("unable to create CSV: %s", err)
	}
	defer out.Close()

	writer := csv.NewWriter(out)
	defer writer.Flush()

	// CSV header with temporal features
	header := []string{
		"tick", "entity_index", "class_name", "player_id", "team_num",
		"game_time_minutes", "health_percentage", "mana_percentage", 
		"low_health_risk", "low_mana_risk",
	}
	
	// Add all 30 core properties
	for k := range mistakeDetectionProperties {
		header = append(header, k)
	}
	
	writer.Write(header)

	p, err := manta.NewStreamParser(f)
	if err != nil {
		log.Fatalf("unable to create parser: %s", err)
	}

	// Track hero entities for better analysis
	heroEntities := make(map[int32]bool)

	// Entity update handler - record every 15 ticks (~0.5 seconds) for finer temporal resolution
	p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
		// Sample every 15 ticks for temporal analysis
		if p.Tick%15 != 0 {
			return nil
		}

		className := e.GetClassName()
		// Focus on hero entities for mistake detection
		if className != "CDOTA_Unit_Hero_Leshrac" && 
		   className != "CDOTA_Unit_Hero_Pudge" &&
		   className != "CDOTA_Unit_Hero_Invoker" &&
		   className != "CDOTA_Unit_Hero_AntiMage" &&
		   className != "CDOTA_Unit_Hero_Drow" &&
		   !heroEntities[e.GetIndex()] {
			// Check if this might be a hero based on properties
			data := e.Map()
			if data["m_iLevel"] != nil || data["m_iPlayerID"] != nil {
				heroEntities[e.GetIndex()] = true
			} else {
				return nil
			}
		}

		data := e.Map()
		
		// Calculate derived temporal features
		derived := calculateDerivedFeatures(data, int32(p.Tick))
		
		row := []string{
			strconv.Itoa(int(p.Tick)),
			strconv.Itoa(int(e.GetIndex())),
			className,
			toString(data["m_iPlayerID"]),
			toString(data["m_iTeamNum"]),
		}
		
		// Add derived features
		for _, key := range []string{"game_time_minutes", "health_percentage", "mana_percentage", "low_health_risk", "low_mana_risk"} {
			row = append(row, derived[key])
		}

		// Add all 30 core properties
		for k := range mistakeDetectionProperties {
			row = append(row, toString(data[k]))
		}
		
		writer.Write(row)
		return nil
	})

	log.Println("Starting replay parse for mistake detection...")
	err = p.Start()
	if err != nil {
		log.Fatalf("error while parsing replay: %s", err)
	}
	
	log.Printf("Mistake detection features extracted successfully!")
	log.Printf("Output saved to: %s", outputFile)
	log.Println("\nFeatures included:")
	log.Println("- 30 core properties for mistake detection")
	log.Println("- Temporal features (game time, health/mana percentages)")
	log.Println("- Risk indicators (low health/mana warnings)")
	log.Println("- Higher resolution sampling (0.5 second intervals)")
}